"""Ordered estimation of the nuisance projector."""

import torch
from torch import Tensor


def _symmetric(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.T)


def _leading_basis(scatter: Tensor, rank: int, energy_threshold: float) -> Tensor:
    if rank == 0:
        return scatter[:, :0]
    scatter = _symmetric(torch.nan_to_num(scatter, posinf=0.0, neginf=0.0))
    if scatter.abs().amax() <= 1e-8:
        return scatter[:, :0]

    eigenvalues, eigenvectors = torch.linalg.eigh(scatter.double())
    eigenvalues = eigenvalues.to(scatter.dtype)
    descending = eigenvalues.argsort(descending=True)
    positive = descending[eigenvalues[descending] > 1e-12]
    if positive.numel() == 0:
        return scatter[:, :0]
    eigenvalues = eigenvalues[positive]
    energy = eigenvalues.cumsum(dim=0) / eigenvalues.sum()
    energy_rank = int(torch.searchsorted(energy, energy_threshold).item()) + 1
    selected = positive[: min(rank, energy_rank)]
    return eigenvectors[:, selected].to(scatter.dtype).contiguous()


def _orthogonalize(basis: Tensor, previous: Tensor) -> Tensor:
    if previous.shape[1]:
        # A second pass reduces numerical overlap with previously selected directions.
        for _ in range(2):
            basis = basis - previous @ (previous.T @ basis)
    vectors, values, _ = torch.linalg.svd(basis.double(), full_matrices=False)
    return vectors[:, values.to(basis.dtype) > 1e-7].to(basis.dtype).contiguous()


def nuisance_projector(
    scatters: Tensor,
    max_rank: int,
    order_ranks: tuple[int, ...],
    thresholds: tuple[float, ...],
) -> Tensor:
    """Select each order's leading directions in the remaining subspace."""
    if len(scatters) == 1:
        basis = _leading_basis(
            scatters[0], min(max_rank, order_ranks[0]), thresholds[0]
        )
        return basis @ basis.T

    dim = scatters.shape[-1]
    identity = torch.eye(dim, device=scatters.device, dtype=scatters.dtype)
    remaining = identity
    basis = scatters.new_empty((dim, 0))
    for scatter, rank_limit, threshold in zip(scatters, order_ranks, thresholds):
        rank_left = max_rank - basis.shape[1]
        if rank_left == 0:
            break
        if rank_limit == 0:
            continue
        residual_scatter = _symmetric(remaining @ scatter @ remaining)
        directions = _leading_basis(
            residual_scatter, min(rank_left, rank_limit), threshold
        )
        if directions.shape[1]:
            directions = _orthogonalize(directions, basis)
        if directions.shape[1]:
            basis, _ = torch.linalg.qr(
                torch.cat((basis, directions), dim=1), mode="reduced"
            )
            remaining = _symmetric(identity - basis @ basis.T)

    return _symmetric(basis @ basis.T)
