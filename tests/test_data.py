import numpy as np
import pytest

from flare_reconstruction.data import CHANNELS, list_shot_ids, load_shot, load_splits, save_splits, split_shots


def write_shot(data_root, shot_id):
    """Write a small shot whose values encode the channel, frame, R index and Z index."""
    file_time = np.arange(259.0, 343.0, 0.5) * 1e-6  # seconds
    R = np.array([64.0, 64.5, 65.0, 65.5], dtype=np.float32)
    Z = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    frame, i, j = np.meshgrid(np.arange(len(file_time)), np.arange(len(R)), np.arange(len(Z)), indexing="ij")
    for number, channel in enumerate(CHANNELS):
        folder = data_root / f"{channel}_cropped_05us"
        folder.mkdir(exist_ok=True)
        field = (number * 1e6 + frame * 100 + i * 10 + j).astype(np.float32)
        np.savez(folder / f"shot{shot_id}.npz", field=field, T=file_time, R=R, Z=Z)


def test_load_shot_selects_the_times_and_keeps_the_axis_order(tmp_path):
    write_shot(tmp_path, 7)
    assert list_shot_ids(tmp_path) == [7]

    shot = load_shot(tmp_path, 7, time=np.arange(261, 341), grid_shape=(4, 3))

    assert shot.B.shape == (80, 4, 3, 3)
    assert shot.JY.shape == (80, 4, 3)
    # 261 us is raw frame 4, and each microsecond advances two raw frames.
    assert shot.B[1, 2, 1, 1] == 1e6 + 6 * 100 + 2 * 10 + 1  # BZ
    assert shot.JY[79, 3, 2] == 3e6 + 162 * 100 + 3 * 10 + 2


def test_split_shots_is_disjoint_complete_and_repeatable():
    shot_ids = list(range(5000, 5100))
    fractions = {"train": 0.70, "validation": 0.15, "test": 0.15}

    splits = split_shots(shot_ids, fractions, seed=0)

    assert [len(splits[name]) for name in ("train", "validation", "test")] == [70, 15, 15]
    assert sorted(splits["train"] + splits["validation"] + splits["test"]) == shot_ids
    assert splits == split_shots(reversed(shot_ids), fractions, seed=0)


def test_save_splits_refuses_to_replace_a_different_split(tmp_path):
    path = tmp_path / "splits.json"
    splits = {"train": [1], "validation": [2], "test": [3]}
    save_splits(path, splits, seed=0)
    assert load_splits(path) == splits

    with pytest.raises(FileExistsError):
        save_splits(path, {"train": [2], "validation": [1], "test": [3]}, seed=0)
