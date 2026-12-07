import csv

import numpy as np
import pytest
import torch
from test_train import make_study

from flare_reconstruction.analysis import current_parts, equivalent_sites, run_analysis, site_distances
from flare_reconstruction.baselines import run_baselines
from flare_reconstruction.metrics import ERROR_NAMES, mean_error, read_errors
from flare_reconstruction.operators import compute_current_density
from flare_reconstruction.sites import GRID_SHAPES, SITE_COUNTS
from flare_reconstruction.train import train

R = 64 + 0.5 * torch.arange(6)
Z = torch.arange(-2.0, 3.0)
R_grid, Z_grid = torch.meshgrid(R, Z, indexing="ij")


def test_distance_to_the_nearest_site_is_in_cm():
    distances = site_distances(torch.tensor([0, 29]), R, Z)  # the sites are two opposite corners of the grid

    assert distances[0] == distances[29] == 0
    assert distances[1] == 1.0 and distances[5] == 0.5  # one step along Z, one step along R
    assert distances[12].item() == pytest.approx(5**0.5)  # 1 cm along R and 2 cm along Z from the first site


def test_parts_of_the_current_error_add_up_and_cancel_for_an_error_without_curl():
    error = torch.randn(4, 30, 3)  # gauss
    a2, b2, ab = current_parts(error, R, Z).tolist()
    grid = error.unflatten(1, (6, 5)) * 1e-4  # tesla
    current = 1e-6 * compute_current_density(grid[..., 0], grid[..., 1], R * 1e-2, Z * 1e-2)  # MA/m^2
    assert a2 + b2 - 2 * ab == pytest.approx(current.square().sum().item(), rel=1e-4)

    # BR = c Z and BZ = c R have no curl: both derivatives are wrong by c, and the current is exact
    without_curl = torch.stack([7 * Z_grid, 7 * R_grid, 0 * R_grid], dim=-1).reshape(1, 30, 3)
    a2, b2, ab = current_parts(without_curl, R, Z).tolist()
    assert a2 > 0 and a2 == pytest.approx(b2, rel=1e-4)
    assert a2 + b2 - 2 * ab == pytest.approx(0, abs=1e-4 * a2)


def test_equivalent_sites_follow_a_power_law_between_the_counts_where_lse_improves():
    counts = np.array([10, 20, 40, 80])

    assert equivalent_sites(1 / 30, counts, 1 / counts) == pytest.approx(30)
    assert np.isnan(equivalent_sites(1 / 5, counts, 1 / counts))  # worse than LSE at the fewest sites
    assert np.isnan(equivalent_sites(1 / 100, counts, 1 / counts))  # better than LSE at the most sites
    # LSE is worse at 40 sites than at 20, so 40 is left out and the power law runs from 20 to 80
    assert equivalent_sites(0.025, counts, np.array([0.1, 0.05, 0.06, 0.0125])) == pytest.approx(40)


def test_analysis_writes_its_tables_for_the_baselines_and_the_networks(tmp_path):
    config = make_study(tmp_path)
    config["paths"]["tables"] = str(tmp_path / "tables")
    run_baselines(config)
    train(config, "svd", False, rank=3, seed=0)
    train(config, "svd", True, rank=3, seed=0)
    train(config, "attention", False, rank=3, seed=0)

    run_analysis(config)

    def read(name):
        with (tmp_path / "tables" / name).open() as file:
            return list(csv.DictReader(file))

    networks = ["vidon_attention_rank3_seed0", "vidon_svd_lse_rank3_seed0", "vidon_svd_rank3_seed0"]
    distance = read("error_by_distance.csv")
    assert sorted({row["run"] for row in distance}) == sorted(["mean_map", "spline", "lse", *networks])
    for run in ("spline", *networks):
        for n_sites in SITE_COUNTS:
            rows = [row for row in distance if (row["run"], row["n_sites"]) == (run, str(n_sites))]
            assert sum(int(row["n_pixels"]) for row in rows) == 48 * 42
            assert int(rows[0]["n_pixels"]) == n_sites and rows[0]["distance_cm"] == "0"  # the sites themselves
    at_the_sites = [row for row in distance if row["run"] == "spline" and row["distance_cm"] == "0"]
    assert all(float(row["error_BZ"]) < 1e-3 for row in at_the_sites)  # the spline passes through the readings
    assert len(read("current_parts.csv")) == 6 * len(SITE_COUNTS)

    # at the site counts of the study the error of LSE is the one that the baselines saved
    curve = {int(row["n_sites"]): row for row in read("lse_by_site_count.csv")}
    saved = read_errors(tmp_path / "runs" / "lse" / "validation.csv")
    assert sorted(curve) == sorted(GRID_SHAPES)
    for n_sites in SITE_COUNTS:
        for column, names in (("error_B", ERROR_NAMES[:3]), ("error_JY", ERROR_NAMES[3:])):
            expected = mean_error(saved, names, "n_sites", n_sites)
            assert float(curve[n_sites][column]) == pytest.approx(expected, rel=1e-4)
    runs = {row["run"] for row in read("equivalent_sites.csv")}
    assert runs == {"mean_map", "spline", "lse", "lse_per_version", *networks}
