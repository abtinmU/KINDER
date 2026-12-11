"""The KINDER layer."""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from numbers import Integral

import torch
from torch import Tensor, nn

from ._kernels import make_feature_map
from ._prototypes import PrototypeBank
from ._subspace import nuisance_projector

GroupInput = Tensor | Mapping[str, Tensor] | Sequence[Tensor]


def _full_precision(device: torch.device):
    if device.type == "mps":
        available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
        if available is None or not available("mps"):
            return nullcontext()
    return torch.autocast(device_type=device.type, enabled=False)


def _group_ids(values: Tensor, size: int, count: int, name: str, device) -> Tensor:
    if not isinstance(values, Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.shape != (size,) or values.is_complex():
        raise ValueError(f"{name} must contain one integer ID per embedding.")
    values = values.to(device=device)
    ids = values.to(dtype=torch.long)
    invalid = (ids < 0) | (ids >= count) | (values != ids)
    if invalid.any():
        raise ValueError(f"{name} IDs must be integers in [0, {count - 1}].")
    return ids


class KINDER(nn.Module):
    """Estimate and remove group-associated directions from encoder embeddings.

    Set `num_groups` to an integer for a single grouping variable, or to a
    mapping of attribute names to group counts for separate prototype banks.
    Setting `num_classes` estimates prototypes within each task class.
    The output width is available as `output_dim`.
    """

    def __init__(
        self,
        input_dim: int,
        num_groups: int | Mapping[str, int],
        *,
        feature_dim: int = 256,
        order: int = 1,
        kernel: str = "rbf",
        length_scale: float = 1.0,
        kernel_params: Mapping[str, float] | None = None,
        max_rank: int | None = None,
        num_classes: int | None = None,
        prototype_momentum: float = 0.05,
        subspace_decay: float = 0.9,
        rebuild_every: int = 25,
        warmup_steps: int = 250,
        energy_threshold: float = 0.999,
        sketch_dim: int = 64,
        order_ranks: Mapping[int, int] | None = None,
        order_energy_thresholds: Mapping[int, float] | None = None,
        normalize_moments: bool = True,
        seed: int | None = None,
        sketch_seed: int | None = None,
    ):
        super().__init__()
        for name, value in (
            ("input_dim", input_dim),
            ("feature_dim", feature_dim),
            ("order", order),
            ("sketch_dim", sketch_dim),
            ("num_classes", 1 if num_classes is None else num_classes),
        ):
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name, value in (
            ("max_rank", 0 if max_rank is None else max_rank),
            ("rebuild_every", rebuild_every),
            ("warmup_steps", warmup_steps),
        ):
            if not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if not (0 < prototype_momentum <= 1 and 0 <= subspace_decay < 1):
            raise ValueError(
                "Use prototype_momentum in (0, 1] and subspace_decay in [0, 1)."
            )
        if not 0 <= energy_threshold <= 1:
            raise ValueError("energy_threshold must lie in [0, 1].")

        order_ranks = dict(order_ranks or {})
        thresholds = dict(order_energy_thresholds or {})
        for orders in (order_ranks, thresholds):
            if any(not isinstance(q, Integral) or q < 1 for q in orders):
                raise ValueError("Per-order settings must use positive integer orders.")
        if any(
            not isinstance(rank, Integral) or rank < 0 for rank in order_ranks.values()
        ):
            raise ValueError("order_ranks must contain nonnegative integers.")
        if any(not 0 <= threshold <= 1 for threshold in thresholds.values()):
            raise ValueError("Per-order energy thresholds must lie in [0, 1].")

        if isinstance(num_groups, Mapping):
            self.attribute_names = tuple(num_groups)
            group_counts = tuple(num_groups.values())
            if not group_counts or any(
                not isinstance(name, str) or not name for name in self.attribute_names
            ):
                raise ValueError(
                    "num_groups must map nonempty attribute names to group counts."
                )
        else:
            self.attribute_names = ()
            group_counts = (num_groups,)
        if any(
            not isinstance(groups, Integral) or groups < 1 for groups in group_counts
        ):
            raise ValueError("Group counts must be positive integers.")

        self.input_dim = input_dim
        self.order = order
        self.kernel = kernel
        self.num_classes = num_classes
        self.subspace_decay = subspace_decay
        self.rebuild_every = rebuild_every
        self.warmup_steps = warmup_steps
        self.normalize_moments = normalize_moments
        self.feature_map, self.output_dim = make_feature_map(
            input_dim, feature_dim, kernel, length_scale, kernel_params, seed
        )
        sketch_seed = seed if sketch_seed is None else sketch_seed
        self.prototypes = nn.ModuleList(
            PrototypeBank(
                count,
                1 if num_classes is None else num_classes,
                self.output_dim,
                order,
                sketch_dim,
                prototype_momentum,
                None if sketch_seed is None else sketch_seed + 1009 * index,
            )
            for index, count in enumerate(group_counts)
        )
        self.max_rank = (
            self.output_dim if max_rank is None else min(max_rank, self.output_dim)
        )
        self._order_ranks = tuple(
            min(
                order_ranks.get(q, self.output_dim),
                sum(bank.rank_limit(q) for bank in self.prototypes),
            )
            for q in range(1, order + 1)
        )
        self._energy_thresholds = tuple(
            thresholds.get(q, energy_threshold) for q in range(1, order + 1)
        )

        dim = self.output_dim
        identity = torch.eye(dim, dtype=torch.float32, device="cpu")
        self.register_buffer("scatters", identity.new_zeros((order, dim, dim)))
        self.register_buffer("nuisance_projector", torch.zeros_like(identity))
        self.register_buffer("clean_projector", identity)
        self.register_buffer("step", torch.zeros((), dtype=torch.long, device="cpu"))

    def _apply(self, fn, recurse=True):
        # Keep running statistics in at least float32 when converting the model.
        def apply(tensor):
            converted = fn(tensor)
            if converted.dtype in (torch.float16, torch.bfloat16):
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted

        return super()._apply(apply, recurse=recurse)

    def _split_groups(self, groups: GroupInput) -> Sequence[Tensor]:
        if not self.attribute_names:
            return (groups,)
        if isinstance(groups, Mapping):
            for name in self.attribute_names:
                if name not in groups:
                    raise ValueError(f"Missing group IDs for {name!r}.")
            return tuple(groups[name] for name in self.attribute_names)
        if isinstance(groups, Tensor):
            if groups.ndim == 2 and groups.shape[1] == len(self.attribute_names):
                return groups.unbind(dim=1)
        elif isinstance(groups, Sequence) and len(groups) == len(self.attribute_names):
            return groups
        raise ValueError("Supply one group-ID vector for each sensitive attribute.")

    @torch.no_grad()
    def _update_prototypes(self, features, groups, labels):
        size = features.shape[0]
        device = features.device
        if self.num_classes is None:
            labels = torch.zeros(size, dtype=torch.long, device=device)
        else:
            if labels is None:
                raise ValueError("labels are required when num_classes is set.")
            labels = _group_ids(labels, size, self.num_classes, "labels", device)

        group_vectors = [
            _group_ids(group, size, bank.num_groups, name, device)
            for group, bank, name in zip(
                self._split_groups(groups),
                self.prototypes,
                self.attribute_names or ("groups",),
            )
        ]
        if size == 0:
            return
        for bank, group in zip(self.prototypes, group_vectors):
            bank.update(features, group, labels)
        self.step.add_(1)
        if self.rebuild_every and int(self.step) % self.rebuild_every == 0:
            self.rebuild_projector()

    @torch.inference_mode(False)
    @torch.no_grad()
    def rebuild_projector(self) -> None:
        """Refresh the projector from the current running prototypes."""
        with _full_precision(self.scatters.device):
            rows_by_bank = [
                bank.centered_rows(self.normalize_moments) for bank in self.prototypes
            ]
            for scatter, rows in zip(self.scatters, zip(*rows_by_bank)):
                centered = rows[0] if len(rows) == 1 else torch.cat(rows)
                gram = centered.T @ centered
                scatter.mul_(self.subspace_decay).add_(
                    gram, alpha=1.0 - self.subspace_decay
                )

            # Apple MPS cannot run the double-precision spectral decompositions.
            scatters = (
                self.scatters.cpu()
                if self.scatters.device.type == "mps"
                else self.scatters
            )
            projector = nuisance_projector(
                scatters, self.max_rank, self._order_ranks, self._energy_thresholds
            ).to(self.scatters.device)
            identity = torch.eye(
                self.output_dim, device=projector.device, dtype=projector.dtype
            )
            # Replace the buffers so previous forward graphs keep their projectors.
            self.nuisance_projector = projector
            self.clean_projector = identity - projector

    def forward(
        self,
        embeddings: Tensor,
        groups: GroupInput | None = None,
        labels: Tensor | None = None,
        *,
        update: bool | None = None,
        return_components: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Clean a batch of embeddings. By default, update only in training mode."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.input_dim:
            raise ValueError(
                f"embeddings must have shape (batch_size, {self.input_dim})."
            )
        if not embeddings.is_floating_point():
            raise TypeError("embeddings must be floating point.")
        if embeddings.device != self.scatters.device:
            raise ValueError("KINDER and embeddings must be on the same device.")

        update = self.training if update is None else update
        with _full_precision(embeddings.device):
            features = self.feature_map(embeddings.to(self.scatters.dtype))
            if update:
                if groups is None:
                    raise ValueError("groups are required when updating prototypes.")
                self._update_prototypes(features, groups, labels)

            strength = 1.0
            if self.warmup_steps:
                strength = min(1.0, int(self.step) / self.warmup_steps)
            projector = self.clean_projector
            if strength < 1.0:
                identity = torch.eye(
                    self.output_dim, device=features.device, dtype=features.dtype
                )
                projector = identity - strength * self.nuisance_projector
            cleaned = (features @ projector).to(embeddings.dtype)
            if not return_components:
                return cleaned
            nuisance = (features @ self.nuisance_projector).to(embeddings.dtype)
            return {
                "cleaned": cleaned,
                "nuisance": nuisance,
                "features": features.to(embeddings.dtype),
                "projection_strength": features.new_tensor(strength),
            }
