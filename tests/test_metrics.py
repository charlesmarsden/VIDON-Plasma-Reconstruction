import pytest
import torch

from flare_reconstruction.data import Fields
from flare_reconstruction.metrics import compute_errors, evaluate, read_errors, run_contrasts
from flare_reconstruction.operators import MU_0
from flare_reconstruction.sites import SITE_COUNTS, evaluation_shift, grid_layouts

R = 64 + 0.5 * torch.arange(6)
Z = torch.arange(-2.0, 3.0)
std = torch.tensor([100.0, 200.0, 50.0])  # gauss


def test_constant_offset_gives_a_field_error_and_no_current_error():
    reference = torch.randn(2, 30, 3)
    prediction = reference.clone()
    prediction[..., 0] += 2.0  # BR is off by two standard deviations everywhere

    errors = compute_errors(prediction, reference, torch.arange(30), std, R, Z)

    assert torch.allclose(errors, torch.tensor([2.0, 0.0, 0.0, 0.0]).expand(2, 4), atol=1e-4)


def test_current_error_has_the_known_size_in_MA_per_m2():
    # an error of BR = a Z and BZ = b R, in gauss and cm, is a current error of (a - b) / mu_0
    a, b = 3.0, 1.0
    R_grid, Z_grid = torch.meshgrid(R, Z, indexing="ij")
    error = torch.stack([a * Z_grid, b * R_grid, torch.zeros_like(R_grid)], dim=-1).reshape(1, 30, 3) / std

    errors = compute_errors(error, torch.zeros(1, 30, 3), torch.arange(30), std, R, Z)

    gauss_per_cm = 1e-4 / 1e-2  # in T/m
    assert errors[0, 3].item() == pytest.approx(1e-6 * (a - b) * gauss_per_cm / MU_0, rel=1e-3)


def test_evaluate_scores_withheld_pixels_and_averages_frames_within_each_shot():
    full_R, full_Z = 64.002 + 0.5 * torch.arange(48), torch.arange(-21.0, 21.0)
    B = torch.randn(2, 3, 48 * 42, 3) * torch.tensor([1.0, 5.0]).view(2, 1, 1, 1)  # shot 1 has 5 times the field
    fields = Fields(full_R, full_Z, torch.zeros(48 * 42, 3), std, {"validation": B}, {})

    errors = evaluate(lambda n_sites, readings: torch.zeros(len(readings), 48 * 42, 3), fields, B)

    layouts = [grid_layouts(n_sites, full_R, full_Z) for n_sites in SITE_COUNTS]
    sites = torch.cat([layout[evaluation_shift(len(layout))] for layout in layouts])
    withheld = torch.tensor([pixel not in set(sites.tolist()) for pixel in range(48 * 42)])
    expected = B[:, :, withheld].square().mean(dim=2).sqrt().mean(dim=1)  # [shot, component]
    assert errors.shape == (3, 2, 4)
    assert withheld.sum() == 48 * 42 - 20 - 50 - 100 + (sites.numel() - sites.unique().numel())
    for site_count_errors in errors:
        assert torch.allclose(site_count_errors[:, :3], expected, rtol=1e-4)


def test_paired_difference_averages_the_seeds_within_a_shot_and_has_its_interval_over_shots(tmp_path):
    def write(name, errors):  # the field errors of three shots, the same at every site count
        (tmp_path / "runs" / name).mkdir(parents=True)
        rows = [f"{shot},late,{n},{e},{e},{e},{2 * e}" for n in SITE_COUNTS for shot, e in enumerate(errors)]
        header = "shot_id,processing_version,n_sites,error_BR,error_BZ,error_BY,error_JY"
        (tmp_path / "runs" / name / "validation.csv").write_text("\n".join([header, *rows]) + "\n")

    write("vidon_learned_rank3_seed0", [0.0, 1.0, 2.0])
    write("vidon_learned_rank3_seed1", [2.0, 3.0, 4.0])  # the two seeds average to 1, 2, 3
    write("vidon_learned_rank3_seed0_S1", [3.0, 5.0, 7.0])  # so the differences of the shots are 2, 3, 4

    run_contrasts({"paths": {"runs": str(tmp_path / "runs"), "tables": str(tmp_path / "tables")}}, 3, "validation")

    rows = read_errors(tmp_path / "tables" / "contrasts_validation.csv")
    assert [row["n_sites"] for row in rows] == ["all", "20", "50", "100"]
    row = rows[0]
    assert (row["first"], row["second"]) == ("vidon_learned_rank3_S1", "vidon_learned_rank3")
    assert (row["seeds_first"], row["seeds_second"], row["n_shots"]) == ("1", "2", "3")
    half_width = 2.484138  # t(0.975, 2 degrees of freedom) * 1 / sqrt(3)
    interval = [float(row[f"B_{part}"]) for part in ("difference", "low", "high")]
    assert interval == pytest.approx([3, 3 - half_width, 3 + half_width], rel=1e-5)
    assert float(row["JY_difference"]) == pytest.approx(6)
