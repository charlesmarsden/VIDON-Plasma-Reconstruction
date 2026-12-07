"""Reconstruction errors on the evaluation layouts."""

import collections
import csv
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
import scipy.stats
import torch

from .operators import METERS_PER_CM, TESLA_PER_GAUSS, compute_current_density
from .sites import SITE_COUNTS, evaluation_shift, grid_layouts

ERROR_NAMES = ("error_BR", "error_BZ", "error_BY", "error_JY")
CONTRASTS = [  # first run and second run of each paired difference, named without the seed; {} is the rank
    ("vidon_learned_rank{}_S1", "vidon_learned_rank{}"),  # a loss term added to the value loss
    ("vidon_learned_rank{}_D1", "vidon_learned_rank{}"),
    ("vidon_learned_rank{}_A1", "vidon_learned_rank{}"),
    ("vidon_learned_rank{}_D1_A1", "vidon_learned_rank{}"),
    ("vidon_learned_rank{}_S1_D1", "vidon_learned_rank{}_S1"),  # and added to the value and gradient losses
    ("vidon_learned_rank{}_S1_A1", "vidon_learned_rank{}_S1"),
    ("vidon_learned_rank{}_S1_D1_A1", "vidon_learned_rank{}_S1"),
    ("vidon_learned_rank{}_S0.1", "vidon_learned_rank{}"),  # the two terms that lower an error, at the weight
    ("vidon_learned_rank{}_A0.1", "vidon_learned_rank{}"),  # that costs the least field error
    ("vidon_attention_rank{}_S0.1", "vidon_attention_rank{}"),
    ("vidon_attention_rank{}_A0.1", "vidon_attention_rank{}"),
    ("vidon_attention_lse_rank{}_S0.1", "vidon_attention_lse_rank{}"),
    ("vidon_attention_lse_rank{}_A0.1", "vidon_attention_lse_rank{}"),
    ("vidon_learned_rank{}", "lse"),
    ("vidon_svd_rank{}", "vidon_learned_rank{}"),
    ("vidon_attention_rank{}", "vidon_learned_rank{}"),
    ("vidon_learned_lse_rank{}", "lse"),
    ("vidon_svd_lse_rank{}", "lse"),
    ("vidon_attention_lse_rank{}", "lse"),
    ("vidon_learned_lse_rank{}", "vidon_svd_lse_rank{}"),
    ("vidon_attention_lse_rank{}", "vidon_learned_lse_rank{}"),
    ("vidon_attention_lse_rank{}", "lse_per_version"),
]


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
    """Mean of the named errors over the rows, or over the rows whose column equals value (nan if there are none)."""
    selected = [row for row in rows if column is None or row[column] == str(value)]
    return sum(float(row[name]) for row in selected for name in names) / (len(selected) * len(names) or math.nan)


def write_table(path, header, rows):
    with Path(path).open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])


def seed_groups(runs_folder, file_name="validation.csv"):
    """The given file of every run that has it, grouped under the name of the run without its seed."""
    groups = collections.defaultdict(list)
    for path in sorted(Path(runs_folder).glob(f"*/{file_name}")):
        groups[re.sub(r"_seed\d+", "", path.parent.name)].append(path)
    return groups


def shot_errors(paths, names, n_sites=None):
    """Mean of the named errors of each shot over the files (seeds) and the site counts, or at one site count."""
    values = collections.defaultdict(list)
    for path in paths:
        for row in read_errors(path):
            if n_sites is None or row["n_sites"] == str(n_sites):
                values[row["shot_id"]].append(sum(float(row[name]) for name in names) / len(names))
    return {shot_id: sum(errors) / len(errors) for shot_id, errors in values.items()}


def paired_interval(first, second, confidence=0.95):
    """Mean over the shots of first - second, with its Student interval: (mean, low, high).

    first and second are {shot: error}. The shots are the independent units, so seeds, frames and site
    counts are averaged within a shot before this.
    """
    if first.keys() != second.keys():
        raise ValueError("the two runs were not scored on the same shots")
    differences = np.array([first[shot_id] - second[shot_id] for shot_id in first])
    t = scipy.stats.t.ppf((1 + confidence) / 2, len(differences) - 1)
    half_width = t * differences.std(ddof=1) / math.sqrt(len(differences))
    return differences.mean(), differences.mean() - half_width, differences.mean() + half_width


def run_contrasts(config, rank, split, family=1):
    """Write and print the paired differences of CONTRASTS on the shots of a split, with their intervals.

    A difference is the error of the first run minus that of the second: a negative one favors the first.
    B is the mean of the BR, BZ and BY errors (normalized) and JY is in MA/m^2. Each is given at every site
    count and over all three. A difference whose runs are not both scored on the split is left out.
    Two networks are compared on the seeds that both have.

    The intervals have confidence 1 - 0.05 / family: 95% each, or 95% jointly for a family of that many
    differences (Bonferroni). A family larger than one is part of the name of the table.
    """
    confidence = 1 - 0.05 / family
    groups = seed_groups(config["paths"]["runs"], f"{split}.csv")

    def files(name):
        """{seed: file} of a run. A method without seeds has the one key None."""
        seeds = (re.search(r"_seed(\d+)", path.parent.name) for path in groups[name])
        return {seed and seed[1]: path for seed, path in zip(seeds, groups[name])}

    rows = []
    for names in CONTRASTS:
        first, second = (name.format(rank) for name in names)
        if first not in groups or second not in groups:
            continue
        runs = [files(first), files(second)]
        shared = runs[0].keys() & runs[1].keys()
        if shared:
            runs = [{seed: run[seed] for seed in shared} for run in runs]
        for n_sites in (None, *SITE_COUNTS):
            intervals = []
            for errors in (ERROR_NAMES[:3], ERROR_NAMES[3:]):
                a, b = (shot_errors(run.values(), errors, n_sites) for run in runs)
                intervals += paired_interval(a, b, confidence)
            rows.append([first, second, n_sites or "all", len(runs[0]), len(runs[1]), len(a), *intervals])
    tables = Path(config["paths"]["tables"])
    tables.mkdir(parents=True, exist_ok=True)
    header = ["first", "second", "n_sites", "seeds_first", "seeds_second", "n_shots"]
    header += [f"{name}_{part}" for name in ("B", "JY") for part in ("difference", "low", "high")]
    write_table(tables / f"contrasts_{split}{'' if family == 1 else f'_family{family}'}.csv", header, rows)
    interval = f"{100 * confidence:.3g}% interval"
    print(f"{'first minus second, ' + split + ' shots, all site counts':72s}        B {interval:>16s}          JY {interval:>16s}")
    for first, second, n_sites, *_, B, B_low, B_high, JY, JY_low, JY_high in rows:
        if n_sites == "all":
            print(
                f"{first + ' - ' + second:72s}{B:+9.4f} [{B_low:+.4f}, {B_high:+.4f}]"
                f"{JY:+9.4f} [{JY_low:+.4f}, {JY_high:+.4f}]"
            )


def summarize(runs_folder, split):
    """Print the mean errors on the shots of a split of every run scored on them, best first.

    B is the mean of the BR, BZ and BY errors (normalized). JY is in MA/m^2. "B train" is the B error of a
    network on the training shots it was also scored on. Runs that differ only in the seed are averaged,
    and "spread" is the standard deviation of their B means.
    """
    B_names, JY_names = ERROR_NAMES[:3], ERROR_NAMES[3:]
    table = []
    for name, paths in seed_groups(runs_folder, f"{split}.csv").items():
        seeds = [read_errors(path) for path in paths]
        rows = sum(seeds, [])
        train_rows = sum((read_errors(p.with_name("train.csv")) for p in paths if p.with_name("train.csv").exists()), [])
        B_train = f"{mean_error(train_rows, B_names):.4f}" if train_rows else ""
        spread = f"{statistics.stdev(mean_error(seed, B_names) for seed in seeds):.4f}" if len(seeds) > 1 else ""
        B = [mean_error(rows, B_names, "n_sites", n_sites) for n_sites in SITE_COUNTS]
        JY = [mean_error(rows, JY_names, "n_sites", n_sites) for n_sites in SITE_COUNTS]
        versions = [mean_error(rows, B_names, "processing_version", version) for version in ("early", "late")]
        table.append((mean_error(rows, B_names), name, len(seeds), spread, B_train, B, JY, versions))

    sites = "".join(f"{n_sites:>8d}" for n_sites in SITE_COUNTS)
    print(f"{'run':36s}{'seeds':>6s}{'B mean':>8s}{'spread':>8s}{'B train':>9s} | B at{sites} | JY at{sites} | B early    late")
    for B_mean, name, n_seeds, spread, B_train, B, JY, versions in sorted(table):
        columns = [" ".join(f"{value:7.4f}" for value in values) for values in (B, JY, versions)]
        print(
            f"{name:36s}{n_seeds:6d}{B_mean:8.4f}{spread:>8s}{B_train:>9s} |      {columns[0]} |       {columns[1]}"
            f" | {columns[2]}"
        )
