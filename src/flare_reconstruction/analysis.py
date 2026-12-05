"""Three analyses of the finished runs on the validation shots, written as tables.

error_by_distance.csv   RMS error of each method against the distance from a pixel to its nearest site
current_parts.csv       the mean squared error of the current density of each method, in three parts
lse_by_site_count.csv   the errors of LSE on lattices of 12 to 208 sites
equivalent_sites.csv    the number of sites at which LSE has the same error as each run

The parts of the current error. With a = d(error of BR)/dZ and b = d(error of BZ)/dR, both as current
densities, the error of the current density is a - b, so its mean square is <a^2> + <b^2> - 2 <a b>. An
error of the field without curl has a = b and gives no error of the current, however large a and b are.
The three parts show whether a method has a small current error because both derivatives are accurate or
because their errors cancel.

The methods are the mean map, the thin-plate spline, LSE and every finished network. LSE per processing
version is only in equivalent_sites.csv, which is computed from the errors that the runs saved.
"""

import csv
import math
from pathlib import Path

import numpy as np
import torch

from .baselines import N_FOLDS, apply_lse, compute_covariances, compute_lse_operators, spline_estimate
from .data import get_device, load_fields
from .metrics import ERROR_NAMES, compute_errors, mean_error, read_errors
from .operators import METERS_PER_CM, MU_0, TESLA_PER_GAUSS, derivative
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


def write_table(path, header, rows):
    with path.open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])


@torch.no_grad()
def run_analysis(config):
    """Write the four tables described at the top of this file into the folder of tables."""
    device = get_device()
    fields = load_fields(config, device)
    frames = fields.B["validation"].flatten(0, 1)
    n_pixels = frames.shape[1]
    n_interior = (len(fields.R) - 2) * (len(fields.Z) - 2)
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
    runs = Path(config["paths"]["runs"])
    for checkpoint in sorted(runs.glob("*/best.pt")):
        if not (checkpoint.parent / "validation.csv").exists():  # the run is still training
            continue
        model, settings = load_network(checkpoint.parent, n_pixels, device)
        if settings["lse"] and settings["config"]["lse_regularization"] != config["lse_regularization"]:
            raise ValueError(f"{checkpoint.parent.name}: the LSE regularization differs from the configuration")
        methods[checkpoint.parent.name] = lambda n_sites, readings, model=model, add_lse=settings["lse"]: (
            model(sites[n_sites], readings) + (lse(n_sites, readings) if add_lse else 0)
        )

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

    tables = Path(config["paths"]["tables"])
    tables.mkdir(parents=True, exist_ok=True)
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
