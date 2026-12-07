"""Four analyses of the finished runs on the validation shots, written as tables, and the scoring of a split.

error_by_distance.csv   RMS error of each method against the distance from a pixel to its nearest site
current_parts.csv       the mean squared error of the current density of each method, in three parts
lse_by_site_count.csv   the errors of LSE on lattices of 12 to 208 sites
equivalent_sites.csv    the number of sites at which LSE has the same error as each run
divergence_benefit.csv  the change of the errors of each shot when the divergence term is added to the loss,
                        with the divergence of the reference maps of the shot

The parts of the current error. With a = d(error of BR)/dZ and b = d(error of BZ)/dR, both as current
densities, the error of the current density is a - b, so its mean square is <a^2> + <b^2> - 2 <a b>. An
error of the field without curl has a = b and gives no error of the current, however large a and b are.
The three parts show whether a method has a small current error because both derivatives are accurate or
because their errors cancel.

The methods are the mean map, the thin-plate spline, LSE and every finished network. LSE per processing
version is only in equivalent_sites.csv, which is computed from the errors that the runs saved.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .baselines import N_FOLDS, apply_lse, compute_covariances, compute_lse_operators, run_baselines, spline_estimate
from .data import get_device, load_fields
from .metrics import (
    ERROR_NAMES,
    compute_errors,
    evaluate,
    mean_error,
    read_errors,
    save_errors,
    seed_groups,
    shot_errors,
    write_table,
)
from .operators import METERS_PER_CM, MU_0, TESLA_PER_GAUSS, compute_divergence, derivative
from .sites import GRID_SHAPES, SITE_COUNTS, evaluation_shift, grid_layouts
from .train import load_network

MA_PER_M2 = 1e-6 * TESLA_PER_GAUSS / METERS_PER_CM / MU_0  # current density in MA/m^2 of a curl of 1 G/cm


def site_distances(sites, R, Z):
    """Distance in cm from every pixel to the nearest of the sites (pixel indices)."""
    coordinates = torch.cartesian_prod(R, Z).cpu().double()
    return (coordinates[:, None] - coordinates[sites.cpu()]).norm(dim=2).min(dim=1).values


def current_parts(error, R, Z):
    """Sums of a^2, b^2 and a b over the frames and the interior grid, for errors [frame, pixel, component] in gauss.

    a and b are defined at the top of this file and are in MA/m^2.
    """
    grid = error.unflatten(1, (len(R), len(Z)))
    a = MA_PER_M2 * derivative(grid[..., 0], Z, axis=-1)[:, 1:-1, :]
    b = MA_PER_M2 * derivative(grid[..., 1], R, axis=-2)[:, :, 1:-1]
    sums = torch.stack([(a * a).sum(dim=(1, 2)), (b * b).sum(dim=(1, 2)), (a * b).sum(dim=(1, 2))])
    # single precision is only enough for the sum within one frame, so the frames are added in double
    return sums.cpu().double().sum(dim=1)


def equivalent_sites(error, counts, lse_errors):
    """The number of sites at which LSE has the given error, for the errors of LSE at ascending site counts.

    Between two counts the error of LSE is taken to follow a power law. A count at which LSE is no better
    than at a smaller count is left out. Returns nan for an error outside the range of the others.
    """
    best = np.minimum.accumulate(lse_errors)
    improves = np.concatenate([[True], best[1:] < best[:-1]])
    log_errors, log_counts = np.log(best[improves])[::-1], np.log(counts[improves])[::-1]
    return float(np.exp(np.interp(np.log(error), log_errors, log_counts, left=np.nan, right=np.nan)))


def reference_divergence(fields, B):
    """RMS over the frames and the interior grid of the reduced divergence of each shot of normalized B, in G/cm."""
    grid = (fields.mean_map + fields.std * B).unflatten(2, (len(fields.R), len(fields.Z)))
    divergence = compute_divergence(grid[..., 0], grid[..., 1], fields.R, fields.Z)
    return divergence.square().mean(dim=(1, 2, 3)).sqrt()


def load_methods(config, fields):
    """The mean map, the spline, LSE and every finished network, as reconstructions at the evaluation lattices.

    Returns {name: function of the site count and the readings [frame, n_sites, component] that gives the
    normalized field}, the function of LSE, which also takes the other site counts of GRID_SHAPES, and
    {site count: the pixels of its evaluation lattice}.
    """
    device = fields.std.device
    n_pixels = len(fields.mean_map)
    covariance = compute_covariances(fields.B["train"].cpu().numpy(), N_FOLDS)[-1:]  # of every training shot
    sites, operators = {}, {}  # site count -> the pixels of its evaluation lattice, and its LSE operator
    for n_sites in sorted(GRID_SHAPES):
        layouts = grid_layouts(n_sites, fields.R, fields.Z)
        sites[n_sites] = layouts[evaluation_shift(len(layouts))]
        operators[n_sites] = torch.tensor(
            compute_lse_operators(covariance, sites[n_sites].cpu().numpy(), config["lse_regularization"]),
            dtype=torch.float32,
            device=device,
        )

    def lse(n_sites, readings):
        return apply_lse(operators[n_sites], readings, torch.zeros(len(readings), dtype=torch.long, device=device))

    spline = {n_sites: spline_estimate(fields, sites[n_sites]) for n_sites in SITE_COUNTS}
    methods = {  # name -> function of the site count and the readings that gives the normalized field
        "mean_map": lambda n_sites, readings: torch.zeros(len(readings), n_pixels, 3, device=device),
        "spline": lambda n_sites, readings: spline[n_sites](readings),
        "lse": lse,
    }
    for checkpoint in sorted(Path(config["paths"]["runs"]).glob("*/best.pt")):
        if not (checkpoint.parent / "validation.csv").exists():  # the run is still training
            continue
        model, settings = load_network(checkpoint.parent, n_pixels, device)
        if settings["lse"] and settings["config"]["lse_regularization"] != config["lse_regularization"]:
            raise ValueError(f"{checkpoint.parent.name}: the LSE regularization differs from the configuration")
        methods[checkpoint.parent.name] = lambda n_sites, readings, model=model, add_lse=settings["lse"]: (
            model(sites[n_sites], readings) + (lse(n_sites, readings) if add_lse else 0)
        )
    return methods, lse, sites


@torch.no_grad()
def run_scoring(config, split):
    """Score the baselines and every finished network on the shots of a split, as <split>.csv in the folder of each.

    The test split is meant to be scored once, when nothing is left to choose.
    """
    run_baselines(config, split)
    fields = load_fields(config, get_device())
    for name, reconstruct in load_methods(config, fields)[0].items():
        if name.startswith("vidon"):  # the baselines are scored above, with LSE per processing version
            save_errors(
                Path(config["paths"]["runs"]) / name / f"{split}.csv",
                evaluate(reconstruct, fields, fields.B[split]),
                fields.shot_ids[split],
                config["paths"]["processing_versions"],
            )


@torch.no_grad()
def run_analysis(config):
    """Write the five tables described at the top of this file into the folder of tables."""
    device = get_device()
    fields = load_fields(config, device)
    methods, lse, sites = load_methods(config, fields)
    runs = Path(config["paths"]["runs"])
    frames = fields.B["validation"].flatten(0, 1)
    n_pixels = frames.shape[1]
    n_interior = (len(fields.R) - 2) * (len(fields.Z) - 2)

    distance_rows, current_rows = [], []
    for n_sites in SITE_COUNTS:
        # bin k holds the pixels more than k - 1 and at most k cm from a site, and bin 0 the sites
        bins = (site_distances(sites[n_sites], fields.R, fields.Z) - 1e-3).ceil().clamp_min(0).long()
        for name, reconstruct in methods.items():
            squares = torch.zeros(n_pixels, 3, dtype=torch.float64)  # squared error summed over the frames
            parts = torch.zeros(3, dtype=torch.float64)
            for batch in frames.split(2048):
                error = reconstruct(n_sites, batch[:, sites[n_sites]]) - batch
                squares += error.square().sum(dim=0).cpu().double()
                parts += current_parts(error * fields.std, fields.R, fields.Z)
            for distance in bins.unique().tolist():
                pixels = bins == distance
                rms = (squares[pixels].sum(dim=0) / (len(frames) * pixels.sum())).sqrt()
                distance_rows.append([name, n_sites, distance, int(pixels.sum()), *rms.tolist()])
            a2, b2, ab = (parts / (len(frames) * n_interior)).tolist()
            correlation = ab / math.sqrt(a2 * b2) if a2 * b2 else math.nan
            current_rows.append([name, n_sites, a2, b2, -2 * ab, a2 + b2 - 2 * ab, correlation])

    # LSE at every site count, scored like the runs: on the pixels that are a site at no site count of the
    # study, here also without the sites of the lattice itself
    withheld = torch.ones(n_pixels, dtype=torch.bool, device=device)
    withheld[torch.cat([sites[n_sites] for n_sites in SITE_COUNTS])] = False
    curve = []
    for n_sites in sorted(GRID_SHAPES):
        scored = withheld.clone()
        scored[sites[n_sites]] = False
        scored = torch.nonzero(scored).squeeze(1)
        errors = torch.cat(
            [
                compute_errors(lse(n_sites, batch[:, sites[n_sites]]), batch, scored, fields.std, fields.R, fields.Z)
                for batch in frames.split(2048)
            ]
        ).mean(dim=0)
        curve.append([n_sites, *GRID_SHAPES[n_sites], errors[:3].mean().item(), errors[3].item()])
    counts = np.array([row[0] for row in curve])
    lse_B, lse_JY = np.array([row[3] for row in curve]), np.array([row[4] for row in curve])

    equivalent_rows = []
    for path in sorted(runs.glob("*/validation.csv")):
        rows = read_errors(path)
        for n_sites in SITE_COUNTS:
            B = mean_error(rows, ERROR_NAMES[:3], "n_sites", n_sites)
            JY = mean_error(rows, ERROR_NAMES[3:], "n_sites", n_sites)
            B_sites, JY_sites = equivalent_sites(B, counts, lse_B), equivalent_sites(JY, counts, lse_JY)
            equivalent_rows.append([path.parent.name, n_sites, B, B_sites, JY, JY_sites])

    # the change of the errors of each shot when the divergence term is added, with the divergence of its maps
    versions = json.loads(Path(config["paths"]["processing_versions"]).read_text())
    shot_ids = [str(shot_id) for shot_id in fields.shot_ids["validation"].tolist()]
    divergence = dict(zip(shot_ids, reference_divergence(fields, fields.B["validation"]).tolist()))
    groups = seed_groups(runs)
    divergence_rows = []
    for name, paths in groups.items():
        without = re.sub(r"_D[\d.]+", "", name)  # the same loss without the divergence term
        if without != name and without in groups:
            changes = []
            for errors in (ERROR_NAMES[:3], ERROR_NAMES[3:]):
                with_term, base = shot_errors(paths, errors), shot_errors(groups[without], errors)
                changes.append({shot_id: with_term[shot_id] - base[shot_id] for shot_id in shot_ids})
            divergence_rows += [
                [name, shot_id, versions[shot_id], divergence[shot_id], changes[0][shot_id], changes[1][shot_id]]
                for shot_id in shot_ids
            ]

    tables = Path(config["paths"]["tables"])
    tables.mkdir(parents=True, exist_ok=True)
    write_table(
        tables / "divergence_benefit.csv",
        ["run", "shot_id", "processing_version", "reference_divergence", "change_B", "change_JY"],
        divergence_rows,
    )
    write_table(
        tables / "error_by_distance.csv",
        ["run", "n_sites", "distance_cm", "n_pixels", "error_BR", "error_BZ", "error_BY"],
        distance_rows,
    )
    write_table(
        tables / "current_parts.csv",
        ["run", "n_sites", "dBR_dZ_part", "dBZ_dR_part", "cross_part", "mse_JY", "correlation"],
        current_rows,
    )
    write_table(tables / "lse_by_site_count.csv", ["n_sites", "n_rows", "n_columns", "error_B", "error_JY"], curve)
    write_table(
        tables / "equivalent_sites.csv",
        ["run", "n_sites", "error_B", "lse_sites_B", "error_JY", "lse_sites_JY"],
        equivalent_rows,
    )
    header = f"{'site count at which LSE has the same error':48s}{'sites':>6s}"
    print(header + f"{'B':>9s}{'LSE at':>8s}{'JY':>9s}{'LSE at':>8s}")
    for name, n_sites, B, B_sites, JY, JY_sites in equivalent_rows:
        print(f"{name:48s}{n_sites:6d}{B:9.4f}{B_sites:8.1f}{JY:9.4f}{JY_sites:8.1f}")
    print("change of the field error of a shot with the divergence term, and its correlation with the divergence of the maps")
    for name in sorted({row[0] for row in divergence_rows}):
        reference, change = np.array([row[3:5] for row in divergence_rows if row[0] == name]).T
        print(f"{name:48s}{change.mean():+9.4f}{np.corrcoef(reference, change)[0, 1]:+8.2f}")
