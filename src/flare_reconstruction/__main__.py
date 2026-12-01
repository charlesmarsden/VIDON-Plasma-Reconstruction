"""Command line entry point: python -m flare_reconstruction <command>."""

import argparse
import collections
import json
import os
from pathlib import Path

import yaml

from .audit import run_audit
from .data import list_shot_ids, load_splits, read_processing_version, save_splits, split_shots


def main():
    parser = argparse.ArgumentParser(prog="python -m flare_reconstruction")
    parser.add_argument("command", choices=["split", "label", "audit"])
    parser.add_argument("--config", default="configs/study.yaml")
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
    else:
        run_audit(config, data_root)


if __name__ == "__main__":
    main()
