"""Finite-dimensional feature maps used by KINDER."""

import math
import random
from numbers import Integral

import torch
from torch import Tensor, nn

_KERNEL_OPTIONS = {
    "rbf": (),
    "laplacian": (),
    "matern": ("smoothness",),
    "rational_quadratic": ("alpha",),
    "linear": (),
    "polynomial": ("degree", "scale", "offset"),
}


def _gamma_precision(
    size: int, shape: float, generator: torch.Generator | None
) -> Tensor:
    """Draw independent Gamma(shape, rate=shape) precisions."""
    seed = torch.empty((), dtype=torch.int64, device="cpu").random_(generator=generator)
    rng = random.Random(seed.item())
    samples = [rng.gammavariate(shape, 1.0 / shape) for _ in range(size)]
    return torch.tensor(samples, dtype=torch.float32, device="cpu")


class _FourierFeatures(nn.Module):
    """Cosine features with frequencies sampled from a kernel's spectrum."""

    def __init__(
        self, input_dim, feature_dim, kernel, length_scale, options, generator
    ):
        super().__init__()
        shape = (input_dim, feature_dim)
        if kernel == "laplacian":
            # Independent Cauchy frequencies give the L1 Laplacian kernel.
            frequencies = torch.empty(shape, device="cpu").cauchy_(generator=generator)
        else:
            frequencies = torch.randn(shape, device="cpu", generator=generator)
            if kernel == "matern":
                smoothness = options.get("smoothness", 1.5)
                if not math.isfinite(smoothness) or smoothness <= 0:
                    raise ValueError("Matérn smoothness must be positive and finite.")
                precision = _gamma_precision(feature_dim, smoothness, generator)
                precision = precision.clamp_min(torch.finfo(precision.dtype).tiny)
                # One precision per column gives a multivariate Student-t spectrum.
                frequencies = frequencies / precision.sqrt()
            elif kernel == "rational_quadratic":
                alpha = options.get("alpha", 1.0)
                if not math.isfinite(alpha) or alpha <= 0:
                    raise ValueError(
                        "Rational quadratic alpha must be positive and finite."
                    )
                precision = _gamma_precision(feature_dim, alpha, generator)
                frequencies = frequencies * precision.sqrt()

        phase = (
            2.0 * math.pi * torch.rand(feature_dim, device="cpu", generator=generator)
        )
        self.register_buffer("frequencies", (frequencies / length_scale).float())
        self.register_buffer("phase", phase.float())
        self.scale = math.sqrt(2.0 / feature_dim)

    def forward(self, embeddings: Tensor) -> Tensor:
        return self.scale * torch.cos(embeddings @ self.frequencies + self.phase)


class _PolynomialFeatures(nn.Module):
    """Approximate a polynomial kernel with products of signed projections."""

    def __init__(self, input_dim, feature_dim, options, generator):
        super().__init__()
        degree = options.get("degree", 2)
        scale = options.get("scale", 1.0)
        offset = options.get("offset", 1.0)
        if not isinstance(degree, Integral) or degree < 1:
            raise ValueError("Polynomial degree must be a positive integer.")
        if (
            not math.isfinite(scale)
            or not math.isfinite(offset)
            or min(scale, offset) < 0
        ):
            raise ValueError(
                "Polynomial scale and offset must be finite and nonnegative."
            )

        shape = (degree, input_dim + 1, feature_dim)
        signs = torch.randint(0, 2, shape, device="cpu", generator=generator)
        signs = signs.float().mul_(2).sub_(1)
        self.register_buffer("weights", signs[:, :input_dim] * math.sqrt(scale))
        self.register_buffer("bias", signs[:, input_dim] * math.sqrt(offset))
        self.scale = 1.0 / math.sqrt(feature_dim)

    def forward(self, embeddings: Tensor) -> Tensor:
        projected = torch.einsum("nd,kdf->nkf", embeddings, self.weights)
        return self.scale * (projected + self.bias).prod(dim=1)


def make_feature_map(
    input_dim, feature_dim, kernel, length_scale, kernel_params, seed
) -> tuple[nn.Module, int]:
    """Construct a feature map and return its output width."""
    if kernel not in _KERNEL_OPTIONS:
        raise ValueError(
            f"Unknown kernel {kernel!r}. Choose from {', '.join(_KERNEL_OPTIONS)}."
        )
    options = dict(kernel_params or {})
    unknown = options.keys() - set(_KERNEL_OPTIONS[kernel])
    if unknown:
        raise ValueError(f"Unsupported parameters for {kernel!r}: {sorted(unknown)}.")
    if kernel == "linear":
        return nn.Identity(), input_dim

    generator = (
        None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
    )
    if kernel == "polynomial":
        return _PolynomialFeatures(
            input_dim, feature_dim, options, generator
        ), feature_dim
    if not math.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be positive and finite.")
    return _FourierFeatures(
        input_dim, feature_dim, kernel, length_scale, options, generator
    ), feature_dim
