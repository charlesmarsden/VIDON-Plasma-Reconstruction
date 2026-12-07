"""The figures of the study, drawn from the files that the other commands wrote.

error_by_site_count.png   field and current errors of the methods against the number of sites
trunk_and_branch.png      trunk and branch errors of the networks with a trunk
error_by_distance.png     field error against the distance to the nearest site
loss_conditions.png       field against current error under the loss conditions and the weights of one term
example_maps.png          one validation frame: the reference, the spline, LSE and the best network

All errors are on the validation shots. Runs that differ only in the seed are averaged, and the bars in
the first figure are the standard deviation between the seeds.
"""

import collections
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .analysis import load_methods
from .data import frame_times, get_device, load_fields
from .metrics import ERROR_NAMES, mean_error, read_errors, seed_groups, shot_errors
from .operators import METERS_PER_CM, TESLA_PER_GAUSS, compute_current_density
from .plotting import plot_prettier
from .sites import SITE_COUNTS
from .train import LOSS_TERMS

LABELS = {  # kind of method -> its name in the figures; a network is a run named <kind>_rank<rank>
    "spline": "Spline",
    "lse": "LSE",
    "lse_per_version": "LSE per version",
    "vidon_learned": "VIDON",
    "vidon_svd": "SVD-VIDON",
    "vidon_attention": "VIDON-A",
    "vidon_learned_lse": "LSE+VIDON",
    "vidon_svd_lse": "LSE+SVD-VIDON",
    "vidon_attention_lse": "LSE+VIDON-A",
}
COLORS = dict(zip(LABELS, plt.cm.tab10.colors))
B_LABEL, JY_LABEL = "Field error (training standard deviations)", "Current error (MA/m²)"


def run_name(kind, rank):
    return f"{kind}_rank{rank}" if kind.startswith("vidon") else kind


def style(kind):
    """The same color for a method in every figure, and dashed lines for the methods without a network."""
    return {"color": COLORS[kind], "linestyle": "-" if kind.startswith("vidon") else "--", "label": LABELS[kind]}


def save(figure, path):
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_error_by_site_count(groups, rank, path):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for axis, errors, label in zip(axes, (ERROR_NAMES[:3], ERROR_NAMES[3:]), (B_LABEL, JY_LABEL)):
        for kind in LABELS:
            seeds = [
                [mean_error(rows, errors, "n_sites", n_sites) for n_sites in SITE_COUNTS]
                for rows in map(read_errors, groups.get(run_name(kind, rank), []))
            ]
            if seeds:
                axis.errorbar(
                    SITE_COUNTS, np.mean(seeds, axis=0), np.std(seeds, axis=0), marker="o", markersize=4, capsize=2,
                    **style(kind),
                )
        axis.set(xscale="log", yscale="log", xlabel="Number of sites", ylabel=label)
        axis.set_xticks(SITE_COUNTS, labels=SITE_COUNTS, minor=False)
        axis.xaxis.set_minor_locator(plt.NullLocator())
    axes[1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    save(figure, path)


def plot_trunk_and_branch(runs, rank, n_pixels, path):
    """Stacked mean squared errors. The line is the error with the coefficients that LSE gives in the same trunk."""
    groups = seed_groups(runs, "decomposition.csv")
    kinds = [kind for kind in LABELS if run_name(kind, rank) in groups]
    figure, axes = plt.subplots(1, len(SITE_COUNTS), figsize=(12, 4), sharey=True, layout="constrained")
    for axis, n_sites in zip(axes, SITE_COUNTS):
        for x, kind in enumerate(kinds):
            rows = [
                row
                for decomposition in groups[run_name(kind, rank)]
                for row in read_errors(decomposition)
                if (row["split"], row["n_sites"]) == ("validation", str(n_sites))
            ]
            trunk, branch, lse_branch = (
                np.mean([float(row[name]) / (float(row["n_columns"]) * n_pixels) for row in rows])
                for name in ("trunk_error", "branch_error", "lse_branch_error")
            )
            first = x == 0  # one legend entry for each part
            axis.bar(x, trunk, color="0.6", label="Trunk error" if first else None)
            axis.bar(x, branch, bottom=trunk, color="C0", label="Branch error" if first else None)
            axis.plot(
                [x - 0.4, x + 0.4], [trunk + lse_branch] * 2, color="k", label="With the coefficients of LSE" if first else None
            )
        axis.set_xticks(range(len(kinds)), [LABELS[kind] for kind in kinds], rotation=30, ha="right")
        axis.set_title(f"{n_sites} sites")
    axes[0].set_ylabel("Mean squared error (normalized)")
    axes[-1].legend(fontsize=8, frameon=False, loc="upper right")
    save(figure, path)


def plot_error_by_distance(tables, rank, path):
    rows = read_errors(tables / "error_by_distance.csv")
    figure, axes = plt.subplots(1, len(SITE_COUNTS), figsize=(13, 4), sharey=True, layout="constrained")
    for axis, n_sites in zip(axes, SITE_COUNTS):
        for kind in LABELS:
            errors = collections.defaultdict(list)  # distance -> the error of each seed
            for row in rows:
                if (re.sub(r"_seed\d+", "", row["run"]), row["n_sites"]) == (run_name(kind, rank), str(n_sites)):
                    errors[int(row["distance_cm"])].append(np.mean([float(row[name]) for name in ERROR_NAMES[:3]]))
            if errors:
                distances = sorted(errors)
                axis.plot(distances, [np.mean(errors[d]) for d in distances], marker="o", markersize=3, **style(kind))
        axis.set(title=f"{n_sites} sites", xlabel="Distance to the nearest site (cm)")
    axes[0].set_ylabel(B_LABEL)
    axes[-1].legend(fontsize=8, frameon=False)
    save(figure, path)


def plot_loss_conditions(groups, rank, path):
    """A point for each of the eight conditions at weight 1, and a line through the weights of each single term."""
    base = run_name("vidon_learned", rank)
    points = {}  # the terms of a run, as ((letter, weight), ...) -> its field and current errors
    for name, paths in groups.items():
        match = re.fullmatch(base + r"((?:_[SDA][\d.]+)*)", name)
        if match:
            rows = sum(map(read_errors, paths), [])
            terms = tuple((letter, float(weight)) for letter, weight in re.findall(r"_([SDA])([\d.]+)", match[1]))
            points[terms] = (mean_error(rows, ERROR_NAMES[:3]), mean_error(rows, ERROR_NAMES[3:]))
    figure, axis = plt.subplots(figsize=(6.5, 5))
    for term, letter in LOSS_TERMS.items():
        weights = sorted(terms[0][1] for terms in points if len(terms) == 1 and terms[0][0] == letter)
        if weights and () in points:
            line = [points[()]] + [points[((letter, weight),)] for weight in weights]
            span = f", weights {weights[0]:g} to {weights[-1]:g}" if len(weights) > 1 else ""
            axis.plot(*zip(*line), marker=".", label=f"{term} term ({letter}){span}")
    for terms, (B, JY) in points.items():
        if all(weight == 1 for _, weight in terms):
            axis.scatter(B, JY, color="k", zorder=3)
            axis.annotate("V" + "".join(letter for letter, _ in terms), (B, JY), xytext=(5, 5), textcoords="offset points")
    if "lse" in groups:
        rows = read_errors(groups["lse"][0])
        B, JY = mean_error(rows, ERROR_NAMES[:3]), mean_error(rows, ERROR_NAMES[3:])
        axis.scatter(B, JY, marker="*", s=90, color="C3", label="LSE")
    axis.set(xlabel=B_LABEL, ylabel=JY_LABEL)
    axis.margins(0.1)  # room for the names of the conditions
    axis.legend(fontsize=8, frameon=False)
    save(figure, path)


@torch.no_grad()
def plot_example_maps(config, groups, path, n_sites=20):
    """The validation shot with the median field error of LSE, at the middle of the time window."""
    fields = load_fields(config, get_device())
    methods, _, sites = load_methods(config, fields)
    errors = shot_errors(groups["lse"], ERROR_NAMES[:3], n_sites)
    shot_id = sorted(errors, key=errors.get)[len(errors) // 2]
    B = fields.B["validation"][fields.shot_ids["validation"].tolist().index(int(shot_id))]
    frame = B[len(B) // 2][None]
    networks = {
        name: mean_error(read_errors(Path(config["paths"]["runs"]) / name / "validation.csv"), ERROR_NAMES[:3])
        for name in methods
        if name.startswith("vidon")
    }
    best = min(networks, key=networks.get)
    readings = frame[:, sites[n_sites]]
    columns = {
        "Reference": frame,
        "Spline": methods["spline"](n_sites, readings),
        "LSE": methods["lse"](n_sites, readings),
        LABELS.get(re.sub(r"_rank\d+_seed\d+", "", best), best): methods[best](n_sites, readings),
    }

    R, Z = fields.R.cpu(), fields.Z.cpu()
    site_R, site_Z = torch.cartesian_prod(R, Z)[sites[n_sites].cpu()].T
    labels = ("BR (G)", "BZ (G)", "BY (G)", "JY (MA/m²)")
    figure, axes = plt.subplots(
        len(labels), len(columns), figsize=(3.2 * len(columns), 11), sharex=True, sharey=True, layout="constrained"
    )
    limits, images = {}, {}
    for column, (title, x) in enumerate(columns.items()):
        gauss = (fields.mean_map + fields.std * x[0]).unflatten(0, (len(R), len(Z))).cpu()
        tesla = gauss * TESLA_PER_GAUSS
        current = 1e-6 * compute_current_density(tesla[..., 0], tesla[..., 1], R * METERS_PER_CM, Z * METERS_PER_CM)
        maps = [(gauss[..., c], R, Z) for c in range(3)] + [(current, R[1:-1], Z[1:-1])]
        for row, (values, map_R, map_Z) in enumerate(maps):
            limits.setdefault(row, values.abs().max().item())  # every row has the color scale of its reference
            images[row] = axes[row, column].pcolormesh(
                map_Z, map_R, values, cmap="RdBu_r", vmin=-limits[row], vmax=limits[row], shading="nearest"
            )
            axes[row, column].plot(site_Z, site_R, "k.", markersize=2)
        axes[0, column].set_title(title)
        axes[-1, column].set_xlabel("Z (cm)")
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel("R (cm)")
        figure.colorbar(images[row], ax=axes[row], label=label)
    time = frame_times(config)[len(B) // 2]
    figure.suptitle(f"Validation shot {shot_id} at {time} μs, reconstructed from the {n_sites} sites shown")
    save(figure, path)


def run_figures(config, rank):
    """Draw the five figures described at the top of this file into the folder of figures."""
    plot_prettier(dpi=300)
    runs, tables, figures = (Path(config["paths"][name]) for name in ("runs", "tables", "figures"))
    figures.mkdir(parents=True, exist_ok=True)
    groups = seed_groups(runs)
    plot_error_by_site_count(groups, rank, figures / "error_by_site_count.png")
    plot_trunk_and_branch(runs, rank, math.prod(config["grid_shape"]), figures / "trunk_and_branch.png")
    plot_error_by_distance(tables, rank, figures / "error_by_distance.png")
    plot_loss_conditions(groups, rank, figures / "loss_conditions.png")
    plot_example_maps(config, groups, figures / "example_maps.png")
