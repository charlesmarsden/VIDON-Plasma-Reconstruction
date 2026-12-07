import csv
import json
import math

import numpy as np
import pytest
import torch

from flare_reconstruction.baselines import run_baselines
from flare_reconstruction.data import save_splits
from flare_reconstruction.metrics import ERROR_NAMES, mean_error, read_errors
from flare_reconstruction.operators import MU_0
from flare_reconstruction.train import derive, derived_variances, learning_rate_factor, relative_errors, train


def make_study(folder):
    """Write a small cache of random fields on the real grid and return a configuration that uses it."""
    shot_ids = np.arange(100, 112)
    B = (100 * np.random.default_rng(0).normal(size=(12, 4, 48, 42, 3))).astype(np.float32)
    np.savez(
        folder / "fields.npz",
        B=B,
        shot_ids=shot_ids,
        time=np.arange(261, 265),
        R=64.002 + 0.5 * np.arange(48),
        Z=np.arange(-21.0, 21.0),
    )
    splits = {"train": list(range(100, 108)), "validation": [108, 109], "test": [110, 111]}
    save_splits(folder / "splits.json", splits, seed=0)
    (folder / "versions.json").write_text(json.dumps({str(shot_id): "late" for shot_id in shot_ids}))
    return {
        "paths": {
            "cache": str(folder / "fields.npz"),
            "runs": str(folder / "runs"),
            "splits": str(folder / "splits.json"),
            "processing_versions": str(folder / "versions.json"),
        },
        "time_window_us": [261, 264],
        "time_step_us": 1,
        "lse_regularization": 1e-3,
        "model": {"n_heads": 2, "width": 8},
        "training": {
            "n_updates": 4,
            "batch_size": 6,
            "learning_rate": 1e-3,
            "gradient_clip_norm": 1.0,
            "weight_decay": 1e-4,
            "warmup_fraction": 0.5,
            "final_learning_rate_fraction": 0.01,
            "validate_every": 2,
        },
    }


@pytest.mark.parametrize(
    "trunk, use_lse, learning_rate, name",
    [
        ("learned", False, None, "vidon_learned_rank3_seed0"),
        ("svd", False, 2e-3, "vidon_svd_rank3_seed0_lr0.002"),
        ("attention", False, None, "vidon_attention_rank3_seed0"),
    ],
)
def test_training_writes_finite_errors_under_the_expected_name(tmp_path, trunk, use_lse, learning_rate, name):
    train(make_study(tmp_path), trunk, use_lse, rank=3, seed=0, learning_rate=learning_rate)

    folder = tmp_path / "runs" / name
    with (folder / "validation.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (folder / "train.csv").open() as file:
        train_rows = list(csv.DictReader(file))
    with (folder / "history.csv").open() as file:
        history = list(csv.DictReader(file))
    settings = json.loads((folder / "settings.json").read_text())
    assert len(rows) == 2 * 3  # validation shots x site counts
    assert all(math.isfinite(float(row[column])) for row in rows for column in ("error_BR", "error_JY"))
    assert {int(row["shot_id"]) for row in train_rows} == {100, 105}  # every fifth training shot
    assert [int(row["update"]) for row in history] == [0, 2, 4]
    assert all(math.isfinite(float(row["train_error_B"])) for row in history)
    assert all(float(row["largest_gradient_norm"]) > 0 for row in history[1:])  # no update comes before the first row
    assert settings["config"]["training"]["learning_rate"] == (learning_rate or 1e-3)


@pytest.mark.parametrize(
    "trunk, marked",
    [("learned", "trunk.0.bias"), ("attention", "decoder.query.bias"), ("svd", "value_encoder.0.bias")],
)
def test_network_added_to_lse_starts_from_the_run_without_lse_and_as_lse(tmp_path, trunk, marked):
    config = make_study(tmp_path)
    plain, folder = (tmp_path / "runs" / f"vidon_{trunk}{lse}_rank3_seed0" for lse in ("", "_lse"))
    with pytest.raises(FileNotFoundError, match=plain.name):
        train(config, trunk, True, rank=3, seed=0)

    train(config, trunk, False, rank=3, seed=0)
    state = torch.load(plain / "best.pt")
    state[marked] += 5.0  # marks these weights: a fresh network of the same seed is otherwise as close
    torch.save(state, plain / "best.pt")
    train(config, trunk, True, rank=3, seed=0)
    run_baselines(config)

    with (folder / "history.csv").open() as file:
        start = next(csv.DictReader(file))
    lse_error = mean_error(read_errors(tmp_path / "runs" / "lse" / "validation.csv"), ERROR_NAMES[:3])
    final = torch.load(folder / "best.pt")
    assert torch.allclose(final[marked], state[marked], atol=0.1)
    assert trunk != "svd" or not torch.allclose(final["modes"], state["modes"])  # the modes of the residual
    assert float(start["validation_error_B"]) == pytest.approx(lse_error, rel=1e-5)
    assert json.loads((folder / "settings.json").read_text())["initial_weights"] == plain.name


def test_learning_rate_warms_up_then_decays_to_the_final_fraction():
    factors = [learning_rate_factor(update, 100, 0.1, 0.01) for update in range(100)]

    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == factors[10] == 1.0
    assert all(later < earlier for earlier, later in zip(factors[10:], factors[11:]))
    assert factors[-1] == pytest.approx(0.01, abs=1e-3)


R = 64 + 0.5 * torch.arange(6)
Z = torch.arange(-2.0, 3.0)
R_grid, Z_grid = torch.meshgrid(R, Z, indexing="ij")


def make_frame(BR, BZ, BY):
    return torch.stack([BR, BZ, BY], dim=-1).reshape(1, 30, 3)


def test_loss_terms_see_gradients_current_and_divergence_but_not_offsets():
    variances = {
        "gradient_R": torch.ones(3),
        "gradient_Z": torch.ones(3),
        "current": torch.tensor(1 / MU_0**2),  # the current density is the curl divided by mu_0
        "divergence": torch.tensor(1.0),
    }
    target = make_frame(2 * R_grid, -4 * Z_grid, 7 * R_grid * Z_grid)  # BR = k R with BZ = -2 k Z has no divergence

    offset = relative_errors(target + torch.tensor([0.0, 3.0, 5.0]), target, variances, R, Z)
    assert all(value < 1e-6 for value in offset.values())

    # an error of BR = a Z and BZ = b R has the curl a - b, the gradients a and b, and the divergence a Z / R
    a, b = 3.0, 1.0
    sheared = relative_errors(target + make_frame(a * Z_grid, b * R_grid, 0 * R_grid), target, variances, R, Z)
    assert sheared["current"].item() == pytest.approx((a - b) ** 2, rel=1e-3)
    assert sheared["gradient"].item() == pytest.approx((a**2 + b**2) / 6, rel=1e-3)  # two of the six gradients
    expected = (a * Z_grid / R_grid)[1:-1, 1:-1].square().mean().item()
    assert sheared["divergence"].item() == pytest.approx(expected, rel=1e-2)


def test_variances_of_the_derived_fields_are_taken_over_frames_and_grid():
    torch.manual_seed(0)
    B, mean_map, std = torch.randn(7, 30, 3), torch.randn(30, 3), torch.tensor([2.0, 3.0, 0.5])

    variances = derived_variances(B, mean_map, std, R, Z)

    fields = derive(mean_map + std * B, R, Z)
    assert torch.allclose(variances["gradient_Z"], fields["gradient_Z"].var(dim=(0, 2, 3), unbiased=False), rtol=1e-4)
    assert torch.allclose(variances["divergence"], fields["divergence"].var(unbiased=False), rtol=1e-4)


def test_loss_terms_are_part_of_the_name_and_the_settings_of_a_run(tmp_path):
    train(make_study(tmp_path), "learned", False, rank=3, seed=0, gradient_weight=1.0, current_weight=0.3)

    folder = tmp_path / "runs" / "vidon_learned_rank3_seed0_S1_A0.3"
    settings = json.loads((folder / "settings.json").read_text())
    assert (folder / "validation.csv").exists()
    assert settings["loss_weights"] == {"gradient": 1.0, "divergence": 0.0, "current": 0.3}
    assert len(settings["loss_variances"]["gradient_R"]) == 3
