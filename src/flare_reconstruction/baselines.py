"""Reconstruction methods that need no training: the training mean map, a thin-plate spline and
linear stochastic estimation (LSE)."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RBFInterpolator

from .data import get_device, load_fields
from .metrics import evaluate, save_errors
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts

N_FOLDS = 5


def compute_covariances(B, n_folds):
    """Covariance of the normalized field over frames, jointly over the three components.

    B is [shot, time, pixel, component]. Rows and columns run component by component (3 x pixel).
    Returns [n_folds + 1, 3 x pixel, 3 x pixel]. Entry k leaves out the shots of fold k (shot index modulo
    n_folds), so it can estimate those shots without having seen them. The last entry uses every shot.
    """
    n_shots, n_times, n_pixels, n_components = B.shape
    fold = np.arange(n_shots) % n_folds
    sums = []
    for k in range(n_folds):
        x = B[fold == k].transpose(0, 1, 3, 2).reshape(-1, n_components * n_pixels).astype(np.float64)
        sums.append(x.T @ x)
    total = sum(sums)
    covariances = [(total - sums[k]) / ((fold != k).sum() * n_times) for k in range(n_folds)]
    return np.stack(covariances + [total / (n_shots * n_times)])


def compute_lse_operators(covariances, sites, regularization):
    """Operators [n_covariances, 3 x pixel, 3 x n_sites] that map readings at the sites to the full field.

    Each is C[all, sites] (C[sites, sites] + regularization I)^-1, the linear estimator with the least
    expected squared error under covariance C.
    """
    n_pixels = covariances.shape[-1] // 3
    index = np.concatenate([sites + component * n_pixels for component in range(3)])
    operators = []
    for covariance in covariances:
        A = covariance[np.ix_(index, index)] + regularization * np.eye(len(index))
        operators.append(np.linalg.solve(A, covariance[index]).T)
    return np.stack(operators)


def apply_lse(operators, readings, folds):
    """Estimate the normalized field [batch, pixel, component] from readings [batch, n_sites, component].

    operators is [n_operators, 3 x pixel, 3 x n_sites]; folds [batch] picks the operator of each sample.
    """
    flat = readings.transpose(1, 2).flatten(1)  # [batch, 3 x n_sites], component by component
    estimate = flat.new_zeros(len(flat), operators.shape[1])
    for fold in range(len(operators)):
        selected = torch.nonzero(folds == fold).squeeze(1)
        if len(selected):
            estimate[selected] = flat[selected] @ operators[fold].T
    return estimate.unflatten(1, (readings.shape[2], -1)).transpose(1, 2)


def compute_spline_operator(coordinates, sites):
    """Operator [pixel, n_sites] of the thin-plate spline through values at the sites.

    The spline is linear in the values, so one operator serves every frame and component.
    """
    return RBFInterpolator(coordinates[sites], np.eye(len(sites)), kernel="thin_plate_spline")(coordinates)


def spline_estimate(fields, sites):
    """The thin-plate spline through normalized readings [batch, n_sites, component] at the sites (pixel indices).

    Returns a function of the readings that gives the normalized field [batch, pixel, component].
    """
    sites = torch.as_tensor(sites).cpu().numpy()
    coordinates = torch.cartesian_prod(fields.R, fields.Z).cpu().numpy().astype(np.float64)  # [pixel, 2], cm
    operator = compute_spline_operator(coordinates, sites)
    operator = torch.tensor(operator, dtype=torch.float32, device=fields.std.device)
    # the spline is fitted to the readings in gauss, which adds this constant map in normalized units
    offset = (operator @ fields.mean_map[sites] - fields.mean_map) / fields.std
    return lambda readings: torch.einsum("qm,bmc->bqc", operator, readings) + offset


def run_baselines(config):
    """Score the mean map, the thin-plate spline, LSE and LSE per processing version on the validation shots."""
    fields = load_fields(config, get_device())
    device = fields.std.device
    B_train = fields.B["train"].cpu().numpy()
    sites = {}
    for n_sites in SITE_COUNTS:
        layouts = grid_layouts(n_sites, fields.R, fields.Z)
        sites[n_sites] = layouts[evaluation_shift(len(layouts))].cpu().numpy()
    spline = {n_sites: spline_estimate(fields, sites[n_sites]) for n_sites in SITE_COUNTS}

    def evaluate_lse(train_shots):
        """Validation errors of LSE whose covariance comes from the selected training shots."""
        covariance = compute_covariances(B_train[train_shots], N_FOLDS)[-1:]
        operators = {
            n_sites: torch.tensor(
                compute_lse_operators(covariance, sites[n_sites], config["lse_regularization"]),
                dtype=torch.float32,
                device=device,
            )
            for n_sites in SITE_COUNTS
        }

        def reconstruct(n_sites, readings):
            return apply_lse(operators[n_sites], readings, torch.zeros(len(readings), dtype=torch.long, device=device))

        return evaluate(reconstruct, fields, fields.B["validation"]).cpu()

    errors = {
        "mean_map": evaluate(
            lambda n_sites, readings: torch.zeros(len(readings), *fields.mean_map.shape, device=device),
            fields,
            fields.B["validation"],
        ),
        "spline": evaluate(
            lambda n_sites, readings: spline[n_sites](readings),
            fields,
            fields.B["validation"],
        ),
        "lse": evaluate_lse(np.ones(len(B_train), dtype=bool)),
    }

    # LSE fitted separately to the shots of each processing version, which a single covariance mixes.
    # A network can tell the versions apart from the readings, so this is the fairer bar for it.
    versions = json.loads(Path(config["paths"]["processing_versions"]).read_text())
    errors["lse_per_version"] = torch.zeros_like(errors["lse"])
    for version in sorted(set(versions.values())):
        train_shots = np.array([versions[str(shot_id)] == version for shot_id in fields.shot_ids["train"]])
        validation_shots = torch.tensor([versions[str(s)] == version for s in fields.shot_ids["validation"]])
        errors["lse_per_version"][:, validation_shots] = evaluate_lse(train_shots)[:, validation_shots]

    for name, method_errors in errors.items():
        folder = Path(config["paths"]["runs"]) / name
        folder.mkdir(parents=True, exist_ok=True)
        save_errors(
            folder / "validation.csv",
            method_errors,
            fields.shot_ids["validation"],
            config["paths"]["processing_versions"],
        )
