import csv

import numpy as np
import pytest
import torch
from test_train import make_study

from flare_reconstruction.analysis import (
    current_parts,
    equivalent_sites,
    reference_divergence,
    run_analysis,
    run_scoring,
    site_distances,
)
from flare_reconstruction.baselines import run_baselines
from flare_reconstruction.data import Fields
from flare_reconstruction.decomposition import run_decomposition
from flare_reconstruction.figures import run_figures
from flare_reconstruction.metrics import ERROR_NAMES, mean_error, read_errors, summarize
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


def test_reference_divergence_is_zero_for_a_field_without_divergence():
    # BR = k R, BZ = -2 k Z has no reduced divergence, and BR = k R alone has 2 k
    k = 3.0
    without = torch.stack([k * R_grid, -2 * k * Z_grid, 0 * R_grid], dim=-1).reshape(1, 1, 30, 3)
    radial = torch.stack([k * R_grid, 0 * R_grid, 0 * R_grid], dim=-1).reshape(1, 1, 30, 3)
    fields = Fields(R, Z, torch.zeros(30, 3), torch.ones(3), {}, {})

    divergence = reference_divergence(fields, torch.cat([without, radial]))

    assert divergence.tolist() == pytest.approx([0, 2 * k], abs=1e-3)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """A small study with the baselines, five networks and the tables of the analysis."""
    folder = tmp_path_factory.mktemp("study")
    config = make_study(folder)
    config["paths"].update(tables=str(folder / "tables"), figures=str(folder / "figures"))
    config["grid_shape"] = [48, 42]
    run_baselines(config)
    for trunk, use_lse in (("svd", False), ("svd", True), ("attention", False), ("learned", False)):
        train(config, trunk, use_lse, rank=3, seed=0)
    train(config, "learned", False, rank=3, seed=0, divergence_weight=1.0)
    run_analysis(config)
    return config, folder


def test_analysis_writes_its_tables_for_the_baselines_and_the_networks(study):
    _, folder = study

    def read(name):
        with (folder / "tables" / name).open() as file:
            return list(csv.DictReader(file))

    networks = [f"vidon_{name}_rank3_seed0" for name in ("attention", "svd_lse", "svd", "learned")]
    networks.append("vidon_learned_rank3_seed0_D1")
    distance = read("error_by_distance.csv")
    assert sorted({row["run"] for row in distance}) == sorted(["mean_map", "spline", "lse", *networks])
    for run in ("spline", *networks):
        for n_sites in SITE_COUNTS:
            rows = [row for row in distance if (row["run"], row["n_sites"]) == (run, str(n_sites))]
            assert sum(int(row["n_pixels"]) for row in rows) == 48 * 42
            assert int(rows[0]["n_pixels"]) == n_sites and rows[0]["distance_cm"] == "0"  # the sites themselves
    at_the_sites = [row for row in distance if row["run"] == "spline" and row["distance_cm"] == "0"]
    assert all(float(row["error_BZ"]) < 1e-3 for row in at_the_sites)  # the spline passes through the readings
    assert len(read("current_parts.csv")) == 8 * len(SITE_COUNTS)

    # at the site counts of the study the error of LSE is the one that the baselines saved
    curve = {int(row["n_sites"]): row for row in read("lse_by_site_count.csv")}
    saved = read_errors(folder / "runs" / "lse" / "validation.csv")
    assert sorted(curve) == sorted(GRID_SHAPES)
    for n_sites in SITE_COUNTS:
        for column, names in (("error_B", ERROR_NAMES[:3]), ("error_JY", ERROR_NAMES[3:])):
            expected = mean_error(saved, names, "n_sites", n_sites)
            assert float(curve[n_sites][column]) == pytest.approx(expected, rel=1e-4)
    runs = {row["run"] for row in read("equivalent_sites.csv")}
    assert runs == {"mean_map", "spline", "lse", "lse_per_version", *networks}

    # one row per validation shot for the run with the divergence term: its error minus that of the run without
    benefit = read("divergence_benefit.csv")
    errors = [
        mean_error(read_errors(folder / "runs" / f"vidon_learned_rank3_seed0{terms}" / "validation.csv"), ERROR_NAMES[:3], "shot_id", 108)
        for terms in ("_D1", "")
    ]
    assert [(row["run"], row["shot_id"]) for row in benefit] == [("vidon_learned_rank3_D1", "108"), ("vidon_learned_rank3_D1", "109")]
    assert float(benefit[0]["change_B"]) == pytest.approx(errors[0] - errors[1], abs=1e-6)
    assert float(benefit[0]["reference_divergence"]) > 0


def test_scoring_reproduces_the_validation_errors_and_scores_the_test_shots(study, capsys):
    config, folder = study
    network = folder / "runs" / "vidon_svd_lse_rank3_seed0"
    saved = read_errors(network / "validation.csv")

    run_scoring(config, "validation")
    run_scoring(config, "test")

    for before, after in zip(saved, read_errors(network / "validation.csv"), strict=True):
        assert float(after["error_BZ"]) == pytest.approx(float(before["error_BZ"]), rel=1e-5)
    for name in ("lse_per_version", network.name):
        assert {row["shot_id"] for row in read_errors(folder / "runs" / name / "test.csv")} == {"110", "111"}
    summarize(config["paths"]["runs"], "test")
    assert f"{mean_error(read_errors(network / 'test.csv'), ERROR_NAMES[:3]):.4f}" in capsys.readouterr().out


def test_figures_are_drawn_from_the_files_of_the_runs(study):
    config, folder = study
    run_decomposition(config)
    run_scoring(config, "test")

    run_figures(config, rank=3, split="validation")
    run_figures(config, rank=3, split="test")

    drawn = {path.stem for path in (folder / "figures").glob("*.png") if path.stat().st_size > 0}
    scores = {"error_by_sensor_count", "rank_curve", "loss_conditions"}  # the figures drawn for either split
    analyses = {"trunk_and_branch", "error_by_distance", "example_maps", "example_maps_vidon"}
    assert drawn == scores | {name + "_test" for name in scores} | analyses
