"""Trunk and branch errors of the trained networks, after Heinlein and Taraz (2026), arXiv:2602.21910.

In the notation of that paper, A [n, m] is the target data matrix and A~ = T B^T the network output, with
the trunk matrix T [n, N] and the branch matrix B [m, N]. Here n is the number of grid points and N the
rank. Each of the m columns is one field component of one frame, as the network has to produce it: the
normalized field, or the normalized field minus the LSE estimate for a network added to LSE.

    total error   ||A~ - A||^2           = trunk error + branch error    (equation 3)
    trunk error   ||(I - T T^+) A||^2    A outside the trunk space, which no coefficients can reach
    branch error  ||T (B^T - T^+ A)||^2  the distance in the trunk space to the best coefficients T^+ A

The norms are squared Frobenius norms over every grid point and column. T T^+ is the orthogonal projection
onto the trunk space. The relative error of the paper is sqrt(error) / ||A||.

An SVD trunk spans the leading left singular vectors phi_i (the modes) of the training data matrix, which
has singular values sigma_i and m_train columns. Its branch error is then a sum over modes (equations 7
and 8, appendix H), sum_i ||phi_i^T (A~ - A)||^2, and the loss of mode i is

    L_i = (m_train / m) ||phi_i^T (A~ - A)||^2 / sigma_i^2

The base loss is L_i for a zero coefficient, and is 1 on the training data matrix. The paper multiplies
mode i of its trunk by sigma_i. The trunk here does not, which changes the coefficients but not the trunk
space or any quantity above.

In the paper the input determines the output. Here the sites do not determine the field, so the branch
error also holds what no function of the readings could remove. For comparison the branch error of the
coefficients of the LSE estimate, ||T T^+ (LSE estimate - field)||^2, is reported with it. For a network
added to LSE these are zero coefficients.
"""

import csv
import json
import math
from pathlib import Path

import torch

from .baselines import N_FOLDS, apply_lse, compute_covariances, compute_lse_operators
from .data import get_device, load_fields
from .models import VIDON
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts

ERROR_NAMES = ("total_error", "trunk_error", "branch_error", "lse_branch_error")
MODE_NAMES = ("mode_error", "mode_base", "mode_lse")


@torch.no_grad()
def trunk_space(model):
    """Orthonormal basis [pixel, k] of the space that the trunk functions span on the grid.

    For an SVD trunk the basis vectors are the modes, in order.
    """
    if model.modes is not None:
        return model.modes / math.sqrt(len(model.modes))  # the modes have unit RMS over the grid
    T = model.trunk(model.coordinates).cpu().double()
    U, S, _ = torch.linalg.svd(T, full_matrices=False)
    rank = (S > S[0] * max(T.shape) * torch.finfo(S.dtype).eps).sum()  # the tolerance of torch.linalg.pinv
    return U[:, :rank].float().to(model.coordinates.device)


def squared_errors(output, target, lse_error, basis):
    """Sums of squares over one batch of frames, for the definitions at the top of this file.

    output, target and lse_error (LSE estimate minus field) are [frame, pixel, component], and basis comes
    from trunk_space. The entries named in MODE_NAMES are [k], one value per basis vector: the squared
    coefficients along it of output minus target, of target, and of lse_error.
    """

    def coefficients(maps):
        return torch.einsum("qk,fqc->fkc", basis, maps)

    def total(values, dims):
        # single precision is only enough for the sum within one frame, so the frames are added in double
        return values.square().sum(dim=dims).cpu().double().sum(dim=0)

    optimal = coefficients(target)
    projection = torch.einsum("qk,fkc->fqc", basis, optimal)  # T T^+ A
    lse = coefficients(lse_error)
    return {
        "squared_target": total(target, (1, 2)),
        "total_error": total(output - target, (1, 2)),
        "trunk_error": total(target - projection, (1, 2)),
        "branch_error": total(output - projection, (1, 2)),
        "lse_branch_error": total(lse, (1, 2)),
        "mode_error": total(coefficients(output) - optimal, 2),
        "mode_base": total(optimal, 2),
        "mode_lse": total(lse, 2),
    }


@torch.no_grad()
def run_decomposition(config):
    """Write decomposition.csv, and modes.csv for an SVD trunk, into the folder of every finished network.

    Each network is scored on the training and the validation shots at the evaluation layouts. On the
    training shots LSE leaves out the fold of the shot, as it does in training.
    """
    device = get_device()
    fields = load_fields(config, device)
    n_shots, n_times, n_pixels, _ = fields.B["train"].shape
    layouts = {n_sites: grid_layouts(n_sites, fields.R, fields.Z) for n_sites in SITE_COUNTS}
    sites = {n_sites: layout[evaluation_shift(len(layout))] for n_sites, layout in layouts.items()}
    covariances = compute_covariances(fields.B["train"].cpu().numpy(), N_FOLDS)
    validation = fields.B["validation"].flatten(0, 1)
    data = {  # split -> frames [frame, pixel, component] and the LSE operator of each frame
        "train": (
            fields.B["train"].flatten(0, 1),
            (torch.arange(n_shots, device=device) % N_FOLDS).repeat_interleave(n_times),
        ),
        "validation": (validation, torch.full((len(validation),), N_FOLDS, device=device)),
    }
    n_columns = {split: frames.shape[0] * frames.shape[2] for split, (frames, _) in data.items()}

    print(
        f"{'relative errors':42s}{'split':>11s}{'sites':>6s} |   total   trunk  branch | branch of LSE"
        " | RMS of the total error"
    )
    for checkpoint in sorted(Path(config["paths"]["runs"]).glob("*/best.pt")):
        folder = checkpoint.parent
        if not (folder / "validation.csv").exists():  # the run is still training
            continue
        settings = json.loads((folder / "settings.json").read_text())
        if settings["trunk"] == "attention":  # its output is not a product with a trunk, so it has no trunk space
            continue
        model = VIDON(
            coordinates=torch.zeros(n_pixels, 2),
            rank=settings["rank"],
            n_heads=settings["config"]["model"]["n_heads"],
            width=settings["config"]["model"]["width"],
            modes=torch.zeros(n_pixels, settings["rank"]) if settings["trunk"] == "svd" else None,
        ).to(device)
        # the checkpoint also holds the coordinates, the modes and the output scale
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        basis = trunk_space(model)
        operators = {
            n_sites: torch.tensor(
                compute_lse_operators(
                    covariances, sites[n_sites].cpu().numpy(), settings["config"]["lse_regularization"]
                ),
                dtype=torch.float32,
                device=device,
            )
            for n_sites in SITE_COUNTS
        }

        sums = {}
        for split, (frames, folds) in data.items():
            for n_sites in SITE_COUNTS:
                batches = []
                for x, fold in zip(frames.split(2048), folds.split(2048)):
                    readings = x[:, sites[n_sites]]
                    lse = apply_lse(operators[n_sites], readings, fold)
                    target = x - lse if settings["lse"] else x
                    batches.append(squared_errors(model(sites[n_sites], readings), target, lse - x, basis))
                total = {name: sum(batch[name] for batch in batches) for name in batches[0]}
                closure = total["total_error"] - total["trunk_error"] - total["branch_error"]
                if abs(closure) > 1e-5 * total["total_error"]:
                    raise RuntimeError(f"{folder.name}: the trunk and branch errors do not add up to the total error")
                sums[split, n_sites] = total

        with (folder / "decomposition.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["split", "n_sites", "n_columns", "squared_target", *ERROR_NAMES])
            for (split, n_sites), total in sums.items():
                errors = [total[name].item() for name in ERROR_NAMES]
                writer.writerow([split, n_sites, n_columns[split], total["squared_target"].item(), *errors])
                relative = [math.sqrt(error / total["squared_target"]) for error in errors]
                rms = math.sqrt(errors[0] / (n_pixels * n_columns[split]))
                print(
                    f"{folder.name:42s}{split:>11s}{n_sites:6d} | "
                    + " ".join(f"{value:7.4f}" for value in relative[:3])
                    + f" | {relative[3]:13.4f} | {rms:.4f}"
                )

        if settings["trunk"] == "svd":
            # The modes are the singular vectors of the training data matrix that train() builds: the targets
            # at one site count, or at all three for a network added to LSE, whose targets differ between them.
            matrices = [sums["train", n_sites] for n_sites in (SITE_COUNTS if settings["lse"] else SITE_COUNTS[:1])]
            squared_singular = sum(total["mode_base"] for total in matrices)  # sigma_i^2 = ||phi_i^T A_train||^2
            with (folder / "modes.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["split", "n_sites", "mode", "singular_value", "mode_loss", "base_loss", "lse_loss"])
                for (split, n_sites), total in sums.items():
                    scale = len(matrices) * n_columns["train"] / n_columns[split] / squared_singular
                    losses = torch.stack([total[name] * scale for name in MODE_NAMES], dim=1)
                    for mode, (sigma, mode_losses) in enumerate(zip(squared_singular.sqrt().tolist(), losses.tolist())):
                        writer.writerow([split, n_sites, mode + 1, sigma, *mode_losses])
