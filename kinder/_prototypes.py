"""Running group prototypes in the kernel feature space."""

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

_NORMALIZE_EPS = 1e-6


class PrototypeBank(nn.Module):
    """Maintain means, covariances, and directional sketches for one attribute."""

    def __init__(
        self, num_groups, num_classes, feature_dim, order, sketch_dim, momentum, seed
    ):
        super().__init__()
        self.num_groups = num_groups
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.sketch_dim = sketch_dim
        self.momentum = momentum

        group_shape = (num_groups, num_classes)
        self.register_buffer(
            "counts", torch.zeros(group_shape, dtype=torch.long, device="cpu")
        )
        self.register_buffer(
            "means",
            torch.zeros(*group_shape, feature_dim, dtype=torch.float32, device="cpu"),
        )
        self.register_buffer(
            "covariances",
            self.means.new_zeros((*group_shape, feature_dim, feature_dim))
            if order >= 2
            else None,
        )

        directions = []
        for moment_order in range(3, order + 1):
            generator = None
            if seed is not None:
                generator = torch.Generator(device="cpu").manual_seed(
                    (seed + 1009 * moment_order) % (2**64)
                )
            samples = torch.randn(
                sketch_dim, feature_dim, device="cpu", generator=generator
            )
            directions.append(normalize(samples.float(), dim=1, eps=_NORMALIZE_EPS))
        self.register_buffer(
            "directions", torch.stack(directions) if directions else None
        )
        self.register_buffer(
            "sketches",
            self.means.new_zeros((order - 2, *group_shape, sketch_dim, feature_dim))
            if directions
            else None,
        )

    def rank_limit(self, order: int) -> int:
        rows_per_group = (1, self.feature_dim, self.sketch_dim)[min(order, 3) - 1]
        return min(
            self.feature_dim, self.num_classes * (self.num_groups - 1) * rows_per_group
        )

    @torch.no_grad()
    def update(self, features: Tensor, groups: Tensor, labels: Tensor) -> None:
        cells = labels * self.num_groups + groups
        keep = 1.0 - self.momentum
        for cell in cells.unique().tolist():
            label, group = divmod(cell, self.num_groups)
            batch = features[cells == cell]
            count = batch.shape[0]
            mean = batch.mean(dim=0)
            self.counts[group, label] += count
            self.means[group, label] = (
                keep * self.means[group, label] + self.momentum * mean
            )

            if self.covariances is None:
                continue
            # Central moments are computed within the current group minibatch.
            centered = batch - mean
            covariance = (centered.T @ centered) / count
            self.covariances[group, label] = (
                keep * self.covariances[group, label] + self.momentum * covariance
            )
            if self.directions is not None:
                for index, directions in enumerate(self.directions):
                    powers = (centered @ directions.T).pow(index + 2)
                    sketch = torch.einsum("nd,nk->kd", centered, powers) / count
                    self.sketches[index, group, label] = (
                        keep * self.sketches[index, group, label]
                        + self.momentum * sketch
                    )

    @torch.no_grad()
    def centered_rows(self, normalize_moments: bool) -> list[Tensor]:
        """Return group prototype differences for each order."""
        statistics = [self.means]
        if self.covariances is not None:
            statistics.append(self.covariances)
        if self.sketches is not None:
            statistics.extend(self.sketches.unbind())
        rows_by_order = [[] for _ in statistics]

        for label in range(self.num_classes):
            observed = self.counts[:, label] > 0
            counts = self.counts[observed, label].to(self.means.dtype)
            if counts.numel() < 2:
                continue
            weights = counts / counts.sum()
            for index, prototypes in enumerate(statistics):
                group_rows = prototypes[observed, label].reshape(
                    counts.numel(), -1, self.feature_dim
                )
                pooled = (weights[:, None, None] * group_rows).sum(dim=0, keepdim=True)
                rows = (group_rows - pooled).reshape(-1, self.feature_dim)
                if index > 0 and normalize_moments:
                    rows = normalize(rows, dim=1, eps=_NORMALIZE_EPS)
                rows_by_order[index].append(rows)

        return [
            torch.cat(rows) if rows else self.means.new_empty((0, self.feature_dim))
            for rows in rows_by_order
        ]
