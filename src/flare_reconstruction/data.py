"""Read FLARE shots, list the available shot IDs, split them by shot and cache the time window."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

COMPONENTS = ("BR", "BZ", "BY")
CHANNELS = COMPONENTS + ("JY",)
SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class Shot:
    """One shot at the requested times, in the stored units."""

    shot_id: int
    time: np.ndarray  # [time], microseconds
    R: np.ndarray  # [R], cm
    Z: np.ndarray  # [Z], cm
    B: np.ndarray  # [time, R, Z, component], gauss, components ordered as COMPONENTS
    JY: np.ndarray  # [time, R, Z], MA/m^2


def channel_folder(data_root, channel):
    return Path(data_root) / f"{channel}_cropped_05us"


def frame_times(config):
    """Times of the frames in the study window, in microseconds."""
    start, stop = config["time_window_us"]
    return np.arange(start, stop + 1, config["time_step_us"])


def list_shot_ids(data_root):
    """Return the sorted IDs of the shots that have a file for every channel."""
    ids_per_channel = [
        {int(path.stem.removeprefix("shot")) for path in channel_folder(data_root, channel).glob("shot*.npz")}
        for channel in CHANNELS
    ]
    shot_ids = sorted(set.intersection(*ids_per_channel))
    if not shot_ids:
        raise FileNotFoundError(f"no shots with all of {CHANNELS} under {data_root}")
    return shot_ids


def load_shot(data_root, shot_id, time, grid_shape):
    """Load every channel of one shot at the requested times (microseconds)."""
    fields = {}
    for channel in CHANNELS:
        with np.load(channel_folder(data_root, channel) / f"shot{shot_id}.npz") as file:
            field = file["field"]
            file_time = file["T"] * 1e6
            file_R = file["R"].astype(float)
            file_Z = file["Z"].astype(float)

        if field.shape != (len(file_time), len(file_R), len(file_Z)) or field.shape[1:] != tuple(grid_shape):
            raise ValueError(f"shot {shot_id} {channel}: unexpected field shape {field.shape}")
        frames = np.abs(file_time[:, None] - time).argmin(axis=0)
        if not np.allclose(file_time[frames], time, atol=1e-3):
            raise ValueError(f"shot {shot_id} {channel}: requested times are not in the file")
        if channel == CHANNELS[0]:
            R, Z = file_R, file_Z
        elif not (np.array_equal(file_R, R) and np.array_equal(file_Z, Z)):
            raise ValueError(f"shot {shot_id} {channel}: grid differs from {CHANNELS[0]}")
        fields[channel] = field[frames]

    B = np.stack([fields[component] for component in COMPONENTS], axis=-1)
    return Shot(shot_id, np.asarray(time), R, Z, B, fields["JY"])


def read_processing_version(data_root, shot_id):
    """Label the gridding code that made a shot's maps from the Z length of its uncropped BY map.

    "early": older code, grid reaching Z = +21 cm (43 points). "late": newer code, grid trimmed to 42 points.
    """
    with np.load(Path(data_root) / "BY" / f"shot{shot_id}.npz") as file:
        n_Z = len(file["Z"])
    return {43: "early", 42: "late"}[n_Z]


def split_shots(shot_ids, fractions, seed):
    """Randomly assign whole shots to the train, validation and test splits."""
    shuffled = np.random.default_rng(seed).permutation(sorted(shot_ids)).tolist()
    n_train = round(fractions["train"] * len(shuffled))
    n_validation = round(fractions["validation"] * len(shuffled))
    return {
        "train": sorted(shuffled[:n_train]),
        "validation": sorted(shuffled[n_train : n_train + n_validation]),
        "test": sorted(shuffled[n_train + n_validation :]),
    }


def hash_splits(splits):
    return hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()


def save_splits(path, splits, seed):
    """Write the splits once; refuse to replace a different existing split."""
    record = {"seed": seed, "sha256": hash_splits(splits), **splits}
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != record:
        raise FileExistsError(f"{path} already holds a different split")
    path.write_text(json.dumps(record, indent=1) + "\n")


def load_splits(path):
    """Read the splits and check them against their recorded hash."""
    record = json.loads(Path(path).read_text())
    splits = {name: record[name] for name in SPLIT_NAMES}
    if hash_splits(splits) != record["sha256"]:
        raise ValueError(f"{path}: shot lists do not match the recorded hash")
    return splits


def save_cache(path, data_root, shot_ids, time, grid_shape):
    """Read the time window of every shot once and save all of it as one array."""
    B = np.empty((len(shot_ids), len(time), *grid_shape, len(COMPONENTS)), dtype=np.float32)
    for index, shot_id in enumerate(shot_ids):
        if index % 100 == 0:
            print(f"shot {index} of {len(shot_ids)}", flush=True)
        shot = load_shot(data_root, shot_id, time, grid_shape)
        if index == 0:
            R, Z = shot.R, shot.Z
        elif not (np.array_equal(shot.R, R) and np.array_equal(shot.Z, Z)):
            raise ValueError(f"shot {shot_id}: grid differs from the first shot")
        B[index] = shot.B
    temporary = Path(path).with_suffix(".tmp.npz")
    np.savez(temporary, B=B, shot_ids=np.array(shot_ids), time=time, R=R, Z=Z)
    temporary.replace(path)  # a half-written cache is never left under the final name


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Fields:
    """The cached shots, normalized with training statistics, on one device."""

    R: torch.Tensor  # [R], cm
    Z: torch.Tensor  # [Z], cm
    mean_map: torch.Tensor  # [pixel, component], gauss, mean over the training frames
    std: torch.Tensor  # [component], gauss, standard deviation over the training frames
    B: dict  # split -> (B - mean_map) / std, [shot, time, pixel, component]
    shot_ids: dict  # split -> [shot]


def load_fields(config, device):
    """Load the cache, split it and normalize every split with the training mean map and standard deviations."""
    with np.load(config["paths"]["cache"]) as cache:
        B, shot_ids, time, R, Z = (cache[name] for name in ("B", "shot_ids", "time", "R", "Z"))
    if not np.array_equal(time, frame_times(config)):
        raise ValueError("the cache was built for a different time window; run the cache command again")
    splits = load_splits(config["paths"]["splits"])
    index = {name: np.flatnonzero(np.isin(shot_ids, split)) for name, split in splits.items()}
    if any(len(index[name]) != len(split) for name, split in splits.items()):
        raise ValueError("the cache does not hold every shot of the splits; run the cache command again")

    B = B.reshape(*B.shape[:2], -1, B.shape[-1])  # [shot, time, pixel, component]
    train = B[index["train"]]
    mean_map = train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    return Fields(
        R=torch.from_numpy(R.astype(np.float32)).to(device),
        Z=torch.from_numpy(Z.astype(np.float32)).to(device),
        mean_map=torch.from_numpy(mean_map).to(device),
        std=torch.from_numpy(std).to(device),
        B={name: torch.from_numpy((B[i] - mean_map) / std).to(device) for name, i in index.items()},
        shot_ids={name: shot_ids[i] for name, i in index.items()},
    )
