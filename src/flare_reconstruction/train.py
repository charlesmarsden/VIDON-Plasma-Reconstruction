"""Train one network and score it on the validation shots."""

import csv
import json
import math
import subprocess
import time
from pathlib import Path

import torch

from .baselines import N_FOLDS, apply_lse, compute_covariances, compute_lse_operators
from .data import get_device, load_fields
from .metrics import evaluate, save_errors
from .models import VIDON
from .operators import compute_current_density, compute_divergence, derivative
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts

LOSS_TERMS = {"gradient": "S", "divergence": "D", "current": "A"}  # term -> its letter in the name of a run


def derive(B, R, Z):
    """Gradients, toroidal current density and reduced divergence of fields B [..., pixel, component] in gauss.

    Returns the gradients along R [..., component, R - 2, Z] and along Z [..., component, R, Z - 2], and the
    current density and the divergence [..., R - 2, Z - 2]. R and Z are in cm. The loss terms are ratios of
    these fields to their variances, so the units do not matter.
    """
    grid = B.unflatten(-2, (len(R), len(Z))).movedim(-1, -3)  # [..., component, R, Z]
    BR, BZ = grid[..., 0, :, :], grid[..., 1, :, :]
    return {
        "gradient_R": derivative(grid, R, axis=-2),
        "gradient_Z": derivative(grid, Z, axis=-1),
        "current": compute_current_density(BR, BZ, R, Z),
        "divergence": compute_divergence(BR, BZ, R, Z),
    }


def derived_variances(B, mean_map, std, R, Z):
    """Variance of each field of derive() over the grid and the frames of normalized B [frame, pixel, component].

    The gradients have one variance per component.
    """
    sums = {}
    for frames in B.split(2048):
        for name, values in derive(mean_map + std * frames, R, Z).items():
            moments = torch.stack([values.mean(dim=(-2, -1)), values.square().mean(dim=(-2, -1))])
            # single precision is only enough for the mean within one frame, so the frames are added in double
            sums[name] = sums.get(name, 0) + moments.cpu().double().sum(dim=1)
    return {name: (total[1] / len(B) - (total[0] / len(B)) ** 2).float().to(B.device) for name, total in sums.items()}


def relative_errors(prediction, target, variances, R, Z):
    """The loss terms other than the value loss, for fields [batch, pixel, component] in gauss.

    Each is a mean squared error divided by the training variance of the field it measures: the six
    gradients, the current density, and the divergence. The error of the divergence is the divergence of
    the prediction itself, so a perfect prediction scores zero on it only if the target has no divergence.
    """
    predicted, reference = derive(prediction, R, Z), derive(target, R, Z)

    def relative(name, error):
        return (error.square() / variances[name][..., None, None]).mean()

    return {
        "gradient": (
            relative("gradient_R", predicted["gradient_R"] - reference["gradient_R"])
            + relative("gradient_Z", predicted["gradient_Z"] - reference["gradient_Z"])
        )
        / 2,
        "divergence": relative("divergence", predicted["divergence"]),
        "current": relative("current", predicted["current"] - reference["current"]),
    }


def learning_rate_factor(update, n_updates, warmup_fraction, final_fraction):
    """Linear warm-up to 1, then cosine decay to final_fraction at the last update."""
    n_warmup = math.ceil(warmup_fraction * n_updates)
    if update < n_warmup:
        return (update + 1) / n_warmup
    progress = (update - n_warmup) / (n_updates - n_warmup)
    return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


def load_network(folder, n_pixels, device):
    """The network of a finished run with its best weights, and the settings of the run."""
    settings = json.loads((Path(folder) / "settings.json").read_text())
    model = VIDON(
        coordinates=torch.zeros(n_pixels, 2),
        rank=settings["rank"],
        n_heads=settings["config"]["model"]["n_heads"],
        width=settings["config"]["model"]["width"],
        modes=torch.zeros(n_pixels, settings["rank"]) if settings["trunk"] == "svd" else None,
        attention=settings["trunk"] == "attention",
    ).to(device)
    # the checkpoint also holds the coordinates, the modes, the position encoding and the output scale
    model.load_state_dict(torch.load(Path(folder) / "best.pt", map_location=device))
    return model, settings


def train(
    config,
    trunk,
    use_lse,
    rank,
    seed,
    learning_rate=None,
    gradient_weight=0.0,
    divergence_weight=0.0,
    current_weight=0.0,
):
    """Train a VIDON with a learned or SVD trunk, alone or as a correction added to LSE.

    The trunk "attention" trains the VIDON whose branch gives `rank` latent tokens to an attention decoder.
    learning_rate replaces the one in the configuration and is then part of the name of the run.
    The loss is the value loss plus the terms of relative_errors() times their weights. A term with a
    weight is part of the name of the run, as S, D or A followed by the weight.
    A network added to LSE starts from the weights of the finished run with the same settings and no LSE,
    with its output set to zero.
    """
    weights = {"gradient": gradient_weight, "divergence": divergence_weight, "current": current_weight}
    name = f"vidon_{trunk}{'_lse' if use_lse else ''}_rank{rank}_seed{seed}"
    if learning_rate is not None:
        config = {**config, "training": {**config["training"], "learning_rate": learning_rate}}
        name += f"_lr{learning_rate:g}"
    name += "".join(f"_{LOSS_TERMS[term]}{weight:g}" for term, weight in weights.items() if weight)
    folder = Path(config["paths"]["runs"]) / name
    if (folder / "validation.csv").exists():
        print(f"{name}: already finished")
        return
    # from random weights a learned trunk and an attention decoder never leave the zero output when added
    # to LSE; an SVD trunk does, and starts the same way so that the three have had the same training
    initial = folder.with_name(name.replace("_lse", "", 1)) if use_lse else None
    if initial is not None and not (initial / "validation.csv").exists():
        raise FileNotFoundError(f"{name} starts from the weights of {initial.name}, which has not finished")
    folder.mkdir(parents=True, exist_ok=True)

    device = get_device()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    fields = load_fields(config, device)
    B_train = fields.B["train"]
    n_shots, n_times, n_pixels, _ = B_train.shape
    layouts = {n_sites: grid_layouts(n_sites, fields.R, fields.Z) for n_sites in SITE_COUNTS}
    variances = None  # of the fields that the loss terms measure, over the training frames
    if any(weights.values()):
        variances = derived_variances(B_train.flatten(0, 1), fields.mean_map, fields.std, fields.R, fields.Z)

    operators = {}  # site count -> [shift, fold, 3 x pixel, 3 x n_sites]
    if use_lse:
        covariances = compute_covariances(B_train.cpu().numpy(), N_FOLDS)
        for n_sites, shifted in layouts.items():
            operators[n_sites] = torch.stack(
                [
                    torch.tensor(
                        compute_lse_operators(covariances, sites.cpu().numpy(), config["lse_regularization"]),
                        dtype=torch.float32,
                    )
                    for sites in shifted
                ]
            ).to(device)
        del covariances

    def lse_estimate(n_sites, shift, readings, folds):
        """The estimate the network adds to: LSE, or nothing (the training mean map)."""
        return apply_lse(operators[n_sites][shift], readings, folds) if use_lse else 0.0

    # What the network has to produce: the training fields minus lse_estimate, measured on the evaluation
    # layouts. Its RMS scales the network output, and its leading spatial modes form the SVD trunk.
    second_moment = torch.zeros(n_pixels, n_pixels, dtype=torch.float64)  # summed over frames and components
    n_values = 0
    for n_sites in SITE_COUNTS if use_lse else SITE_COUNTS[:1]:
        shift = evaluation_shift(len(layouts[n_sites]))
        sites = layouts[n_sites][shift]
        for shots in torch.arange(n_shots, device=device).split(32):
            frames = B_train[shots].flatten(0, 1)
            folds = (shots % N_FOLDS).repeat_interleave(n_times)
            residual = frames - lse_estimate(n_sites, shift, frames[:, sites], folds)
            x = residual.transpose(1, 2).flatten(0, 1)  # [frame x component, pixel]
            second_moment += (x.T @ x).cpu().double()
            n_values += x.numel()
    residual_rms = math.sqrt(second_moment.trace().item() / n_values)
    modes = None
    if trunk == "svd":
        eigenvectors = torch.linalg.eigh(second_moment)[1]
        modes = (eigenvectors[:, -rank:].flip(1) * math.sqrt(n_pixels)).float().to(device)  # unit RMS over the grid

    def scale(x):
        return 2 * (x - x[0]) / (x[-1] - x[0]) - 1

    model = VIDON(
        coordinates=torch.cartesian_prod(scale(fields.R), scale(fields.Z)),
        rank=rank,
        n_heads=config["model"]["n_heads"],
        width=config["model"]["width"],
        modes=modes,
        output_scale=residual_rms,
        attention=trunk == "attention",
    ).to(device)
    if initial is not None:
        state = torch.load(initial / "best.pt", map_location=device)
        # the scale and the SVD modes stay those of the residual
        model.load_state_dict({**state, **dict(model.named_buffers())})
        model.zero_output()

    def reconstruct(n_sites, readings, fold=N_FOLDS):
        """Reconstruct at the evaluation layout. LSE uses every training shot, or leaves out one fold of them."""
        shift = evaluation_shift(len(layouts[n_sites]))
        folds = torch.full((len(readings),), fold, device=device)
        return model(layouts[n_sites][shift], readings) + lse_estimate(n_sites, shift, readings, folds)

    B_train_fold = B_train[::N_FOLDS].contiguous()  # the training shots of fold 0

    def evaluate_train():
        """Errors on the training shots of fold 0, scored like the validation shots.

        LSE leaves that fold out, as it does for these shots during training.
        """
        return evaluate(lambda n_sites, readings: reconstruct(n_sites, readings, fold=0), fields, B_train_fold)

    versions_path = config["paths"]["processing_versions"]
    settings = config["training"]
    n_updates = settings["n_updates"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda update: learning_rate_factor(
            update, n_updates, settings["warmup_fraction"], settings["final_learning_rate_fraction"]
        ),
    )
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # git is not installed here
        commit = ""
    record = {
        "name": name,
        "trunk": trunk,
        "lse": use_lse,
        "rank": rank,
        "seed": seed,
        "initial_weights": initial and initial.name,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "output_scale": residual_rms,
        "loss_weights": weights,
        "loss_variances": variances and {name: variance.tolist() for name, variance in variances.items()},
        "device": str(device),
        "torch": torch.__version__,
        "commit": commit,
        "config": config,
    }
    (folder / "settings.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{name}: {record['n_parameters']} parameters on {device}", flush=True)

    best_error = math.inf
    loss = None
    largest_gradient_norm = torch.zeros((), device=device)  # before clipping, since the previous check
    start = time.time()
    with (folder / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "update",
                "learning_rate",
                "train_loss",
                "largest_gradient_norm",
                "train_error_B",
                "validation_error_B",
                "validation_error_JY",
                "minutes",
            ]
        )
        for update in range(n_updates + 1):
            # the check at update 0 scores the starting point: the mean map, or LSE for a correction network
            if update % settings["validate_every"] == 0 or update == n_updates:
                errors = evaluate(reconstruct, fields, fields.B["validation"])
                error_B, error_JY = errors[..., :3].mean().item(), errors[..., 3].mean().item()
                if not math.isfinite(error_B):
                    raise RuntimeError(f"{name}: the validation error is not finite at update {update}")
                if error_B < best_error:
                    best_error = error_B
                    torch.save(model.state_dict(), folder / "best.pt")
                train_error_B = evaluate_train()[..., :3].mean().item()
                minutes = (time.time() - start) / 60
                train_loss = "" if loss is None else loss.item()
                gradient_norm = "" if loss is None else largest_gradient_norm.item()
                largest_gradient_norm = torch.zeros((), device=device)
                writer.writerow(
                    [
                        update,
                        scheduler.get_last_lr()[0],
                        train_loss,
                        gradient_norm,
                        train_error_B,
                        error_B,
                        error_JY,
                        minutes,
                    ]
                )
                file.flush()
                print(
                    f"update {update}: train B {train_error_B:.4f}, validation B {error_B:.4f}, JY {error_JY:.4f}, "
                    f"{minutes:.1f} min",
                    flush=True,
                )
            if update == n_updates:
                break

            shots = torch.randperm(n_shots, generator=generator)[: settings["batch_size"]].to(device)
            loss = 0.0
            for n_sites, shot_index in zip(SITE_COUNTS, shots.chunk(len(SITE_COUNTS))):
                shift = int(torch.randint(len(layouts[n_sites]), (1,), generator=generator))
                sites = layouts[n_sites][shift]
                frame_index = torch.randint(n_times, (len(shot_index),), generator=generator).to(device)
                target = B_train[shot_index, frame_index]
                readings = target[:, sites]
                prediction = model(sites, readings) + lse_estimate(n_sites, shift, readings, shot_index % N_FOLDS)
                group_loss = (prediction - target).square().mean()
                if variances is not None:
                    terms = relative_errors(
                        fields.mean_map + fields.std * prediction,
                        fields.mean_map + fields.std * target,
                        variances,
                        fields.R,
                        fields.Z,
                    )
                    group_loss = group_loss + sum(weights[term] * terms[term] for term in weights)
                loss = loss + group_loss / len(SITE_COUNTS)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # whether gradient spikes made the first runs collapse is not confirmed, so the norm is recorded
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"])
            largest_gradient_norm = torch.maximum(largest_gradient_norm, gradient_norm)
            optimizer.step()
            scheduler.step()

    model.load_state_dict(torch.load(folder / "best.pt"))
    save_errors(folder / "train.csv", evaluate_train(), fields.shot_ids["train"][::N_FOLDS], versions_path)
    # written last: this file marks the run as finished
    errors = evaluate(reconstruct, fields, fields.B["validation"])
    save_errors(folder / "validation.csv", errors, fields.shot_ids["validation"], versions_path)
