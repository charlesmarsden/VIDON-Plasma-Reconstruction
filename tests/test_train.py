import csv
import json
import math

import numpy as np
import pytest

from flare_reconstruction.data import save_splits
from flare_reconstruction.train import learning_rate_factor, train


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
        ("svd", True, 2e-3, "vidon_svd_lse_rank3_seed0_lr0.002"),
        ("attention", True, None, "vidon_attention_lse_rank3_seed0"),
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


def test_learning_rate_warms_up_then_decays_to_the_final_fraction():
    factors = [learning_rate_factor(update, 100, 0.1, 0.01) for update in range(100)]

    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == factors[10] == 1.0
    assert all(later < earlier for earlier, later in zip(factors[10:], factors[11:]))
    assert factors[-1] == pytest.approx(0.01, abs=1e-3)
