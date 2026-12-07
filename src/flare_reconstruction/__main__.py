"""Command line entry point: python -m flare_reconstruction <command>."""

import argparse
import collections
import json
import os
from pathlib import Path

import yaml

from .analysis import run_analysis, run_scoring
from .audit import run_audit
from .baselines import run_baselines
from .data import (
    frame_times,
    list_shot_ids,
    load_splits,
    read_processing_version,
    save_cache,
    save_splits,
    split_shots,
)
from .decomposition import run_decomposition
from .figures import run_figures
from .metrics import run_contrasts, summarize
from .train import train


def main():
    parser = argparse.ArgumentParser(prog="python -m flare_reconstruction")
    parser.add_argument(
        "command",
        choices=[
            "split", "label", "audit", "cache", "baselines", "train", "decompose", "analyze", "summarize", "score",
            "contrast", "figures",
        ],
    )
    parser.add_argument("--config", default="configs/study.yaml")
    parser.add_argument(
        "--trunk",
        choices=["learned", "svd", "attention"],
        default="learned",
        help="train: kind of trunk, or attention for the attention decoder in place of a trunk",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=64,
        help="train: number of spatial functions, or of latent tokens with attention. "
        "contrast, figures: the rank of the networks to use",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="score, contrast, summarize, figures: the shots to use",
    )
    parser.add_argument(
        "--family",
        type=int,
        default=1,
        help="contrast: the number of differences that share the 95%% confidence of the intervals (Bonferroni)",
    )
    parser.add_argument("--lse", action="store_true", help="train: the network is a correction added to LSE")
    parser.add_argument("--seed", type=int, default=0, help="train: random seed")
    parser.add_argument("--learning-rate", type=float, help="train: replaces the learning rate of the configuration")
    for term in ("gradient", "divergence", "current"):
        parser.add_argument(f"--{term}-weight", type=float, default=0.0, help=f"train: weight of the {term} loss term")
    arguments = parser.parse_args()

    config = yaml.safe_load(Path(arguments.config).read_text())
    data_root = os.environ.get("FLARE_DATA_ROOT", config["paths"]["data"])

    if arguments.command == "split":
        seed = config["split"]["seed"]
        shot_ids = [shot_id for shot_id in list_shot_ids(data_root) if shot_id not in config["excluded_shots"]]
        splits = split_shots(shot_ids, config["split"]["fractions"], seed)
        save_splits(config["paths"]["splits"], splits, seed)
        print({name: len(shot_ids) for name, shot_ids in splits.items()})
    elif arguments.command == "label":
        splits = load_splits(config["paths"]["splits"])
        versions = {shot_id: read_processing_version(data_root, shot_id) for shot_id in sorted(sum(splits.values(), []))}
        Path(config["paths"]["processing_versions"]).write_text(json.dumps(versions, indent=1) + "\n")
        for name, shot_ids in splits.items():
            print(name, dict(collections.Counter(versions[shot_id] for shot_id in shot_ids)))
    elif arguments.command == "audit":
        run_audit(config, data_root)
    elif arguments.command == "cache":
        shot_ids = sorted(sum(load_splits(config["paths"]["splits"]).values(), []))
        save_cache(config["paths"]["cache"], data_root, shot_ids, frame_times(config), config["grid_shape"])
    elif arguments.command == "baselines":
        run_baselines(config)
    elif arguments.command == "train":
        train(
            config,
            arguments.trunk,
            arguments.lse,
            arguments.rank,
            arguments.seed,
            arguments.learning_rate,
            arguments.gradient_weight,
            arguments.divergence_weight,
            arguments.current_weight,
        )
    elif arguments.command == "decompose":
        run_decomposition(config)
    elif arguments.command == "analyze":
        run_analysis(config)
    elif arguments.command == "score":
        run_scoring(config, arguments.split)
    elif arguments.command == "contrast":
        run_contrasts(config, arguments.rank, arguments.split, arguments.family)
    elif arguments.command == "figures":
        run_figures(config, arguments.rank, arguments.split)
    else:
        summarize(config["paths"]["runs"], arguments.split)


if __name__ == "__main__":
    main()
