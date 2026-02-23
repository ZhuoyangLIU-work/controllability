"""2D random-direction loss surface visualization (Li et al. 2018).

Computes loss along two random directions in parameter space to
visualize the local loss landscape around a trained checkpoint.
"""

import copy
import logging

import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def compute_loss_landscape(
    model,
    dataloader: DataLoader,
    n_points: int = 21,
    scale: float = 1.0,
    seed: int = 42,
) -> dict:
    """
    Compute 2D loss landscape around current model parameters.

    Args:
        model: trained model
        dataloader: evaluation data
        n_points: number of points per direction (total grid = n_points^2)
        scale: how far to perturb (in units of parameter norm)
        seed: for random direction generation

    Returns:
        dict with 'x', 'y', 'losses' for plotting
    """
    torch.manual_seed(seed)

    # Get current parameters as reference point
    params_ref = {name: p.clone() for name, p in model.named_parameters() if p.requires_grad}

    # Generate two random directions, normalized to parameter scale
    dir1 = _random_direction(params_ref)
    dir2 = _random_direction(params_ref)

    # Compute loss on a grid
    coords = torch.linspace(-scale, scale, n_points)
    losses = torch.zeros(n_points, n_points)

    for i, alpha in enumerate(coords):
        for j, beta in enumerate(coords):
            # Perturb parameters
            _set_params(model, params_ref, dir1, dir2, alpha.item(), beta.item())

            # Compute loss
            total_loss = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch in dataloader:
                    batch = {k: v.to(model.device) for k, v in batch.items()}
                    outputs = model(**batch)
                    total_loss += outputs.loss.item()
                    n_batches += 1
                    if n_batches >= 10:  # Limit for speed
                        break

            losses[i, j] = total_loss / max(n_batches, 1)

    # Restore original parameters
    _set_params(model, params_ref, dir1, dir2, 0.0, 0.0)

    return {
        "x": coords.tolist(),
        "y": coords.tolist(),
        "losses": losses.tolist(),
    }


def _random_direction(params_ref: dict) -> dict:
    """Generate a random direction normalized to match parameter norms (filter-wise)."""
    direction = {}
    for name, param in params_ref.items():
        d = torch.randn_like(param)
        # Filter-wise normalization (Li et al. 2018)
        if d.dim() >= 2:
            for i in range(d.shape[0]):
                d[i] = d[i] / (d[i].norm() + 1e-10) * param[i].norm()
        else:
            d = d / (d.norm() + 1e-10) * param.norm()
        direction[name] = d
    return direction


def _set_params(model, params_ref, dir1, dir2, alpha, beta):
    """Set model parameters to ref + alpha * dir1 + beta * dir2."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in params_ref:
                param.copy_(
                    params_ref[name] + alpha * dir1[name] + beta * dir2[name]
                )
