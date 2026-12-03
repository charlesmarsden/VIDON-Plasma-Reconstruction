"""Reconstruction errors on the evaluation layouts."""

import csv
import json
from pathlib import Path

import torch

from .operators import METERS_PER_CM, TESLA_PER_GAUSS, compute_current_density
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts

ERROR_NAMES = ("error_BR", "error_BZ", "error_BY", "error_JY")


def compute_errors(prediction, reference, withheld, std, R, Z):
    """Errors of normalized fields [frame, pixel, component], one row [4] per frame.

    The first three are the RMSE of BR, BZ and BY at the withheld pixels, each in units of that component's
    training standard deviation. The last is the RMSE of the current density (dBR/dZ - dBZ/dR) / mu_0
    over the interior grid, in MA/m^2.
    """
    error = prediction - reference
    field_error = error[:, withheld].square().mean(dim=1).sqrt()
    error_tesla = (error * std * TESLA_PER_GAUSS).unflatten(1, (len(R), len(Z)))
    JY_error = 1e-6 * compute_current_density(
        error_tesla[..., 0], error_tesla[..., 1], R * METERS_PER_CM, Z * METERS_PER_CM
    )
    return torch.cat([field_error, JY_error.square().mean(dim=(1, 2)).sqrt()[:, None]], dim=1)


@torch.no_grad()
def evaluate(reconstruct, fields, B, batch_size=2048):
    """Errors of one method on the shots B [shot, time, pixel, component], averaged over the frames of each shot.

    Returns [site count, shot, 4]. reconstruct(n_sites, readings) returns the normalized field
    [frame, pixel, component] from the readings [frame, n_sites, component] at the evaluation layout.
    Pixels that are a site at any site count are not scored for the field, so every site count is scored
    on the same pixels.
    """
    frames = B.flatten(0, 1)
    layouts = {n_sites: grid_layouts(n_sites, fields.R, fields.Z) for n_sites in SITE_COUNTS}
    sites = {n_sites: layout[evaluation_shift(len(layout))] for n_sites, layout in layouts.items()}
    withheld = torch.ones(frames.shape[1], dtype=torch.bool, device=frames.device)
    withheld[torch.cat(list(sites.values()))] = False
    withheld = torch.nonzero(withheld).squeeze(1)

    errors = []
    for n_sites in SITE_COUNTS:
        per_frame = torch.cat(
            [
                compute_errors(
                    reconstruct(n_sites, batch[:, sites[n_sites]]), batch, withheld, fields.std, fields.R, fields.Z
                )
                for batch in frames.split(batch_size)
            ]
        )
        errors.append(per_frame.unflatten(0, (len(B), -1)).mean(dim=1))
    return torch.stack(errors)


def save_errors(path, errors, shot_ids, processing_versions_path):
    """Write one row per shot and site count."""
    versions = json.loads(Path(processing_versions_path).read_text())
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["shot_id", "processing_version", "n_sites", *ERROR_NAMES])
        for n_sites, shot_errors in zip(SITE_COUNTS, errors.tolist()):
            for shot_id, values in zip(shot_ids.tolist(), shot_errors):
                writer.writerow([shot_id, versions[str(shot_id)], n_sites, *values])


def read_errors(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))


def mean_error(rows, names, column=None, value=None):
    """Mean of the named errors over the rows, or over the rows whose column equals value."""
    selected = [row for row in rows if column is None or row[column] == str(value)]
    return sum(float(row[name]) for row in selected for name in names) / (len(selected) * len(names))


def summarize(runs_folder):
    """Print the mean validation errors of every finished run, best first.

    B is the mean of the BR, BZ and BY errors (normalized). JY is in MA/m^2. "B train" is the B error of a
    network on the training shots it was also scored on.
    """
    B_names, JY_names = ERROR_NAMES[:3], ERROR_NAMES[3:]
    table = []
    for path in Path(runs_folder).glob("*/validation.csv"):
        rows = read_errors(path)
        train_path = path.with_name("train.csv")
        B_train = f"{mean_error(read_errors(train_path), B_names):.4f}" if train_path.exists() else ""
        B = [mean_error(rows, B_names, "n_sites", n_sites) for n_sites in SITE_COUNTS]
        JY = [mean_error(rows, JY_names, "n_sites", n_sites) for n_sites in SITE_COUNTS]
        versions = [mean_error(rows, B_names, "processing_version", version) for version in ("early", "late")]
        table.append((mean_error(rows, B_names), path.parent.name, B_train, B, JY, versions))

    sites = "".join(f"{n_sites:>8d}" for n_sites in SITE_COUNTS)
    print(f"{'run':42s}{'B mean':>8s}{'B train':>9s} | B at{sites} | JY at{sites} | B early    late")
    for B_mean, name, B_train, B, JY, versions in sorted(table):
        columns = [" ".join(f"{value:7.4f}" for value in values) for values in (B, JY, versions)]
        print(f"{name:42s}{B_mean:8.4f}{B_train:>9s} |      {columns[0]} |       {columns[1]} | {columns[2]}")
