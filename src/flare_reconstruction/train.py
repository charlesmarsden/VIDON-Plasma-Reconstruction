"""Train one network on the value loss and score it on the validation shots."""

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
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts


def learning_rate_factor(update, n_updates, warmup_fraction, final_fraction):
    """Linear warm-up to 1, then cosine decay to final_fraction at the last update."""
    n_warmup = math.ceil(warmup_fraction * n_updates)
    if update < n_warmup:
        return (update + 1) / n_warmup
    progress = (update - n_warmup) / (n_updates - n_warmup)
    return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


def train(config, trunk, use_lse, rank, seed, learning_rate=None):
    """Train a VIDON with a learned or SVD trunk, alone or as a correction added to LSE.

    The trunk "attention" trains the VIDON whose branch gives `rank` latent tokens to an attention decoder.
    learning_rate replaces the one in the configuration and is then part of the name of the run.
    """
    name = f"vidon_{trunk}{'_lse' if use_lse else ''}_rank{rank}_seed{seed}"
    if learning_rate is not None:
        config = {**config, "training": {**config["training"], "learning_rate": learning_rate}}
        name += f"_lr{learning_rate:g}"
    folder = Path(config["paths"]["runs"]) / name
    if (folder / "validation.csv").exists():
        print(f"{name}: already finished")
        return
    folder.mkdir(parents=True, exist_ok=True)

    device = get_device()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    fields = load_fields(config, device)
    B_train = fields.B["train"]
    n_shots, n_times, n_pixels, _ = B_train.shape
    layouts = {n_sites: grid_layouts(n_sites, fields.R, fields.Z) for n_sites in SITE_COUNTS}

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
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "output_scale": residual_rms,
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
                loss = loss + (prediction - target).square().mean() / len(SITE_COUNTS)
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
