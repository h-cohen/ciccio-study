"""Convert locally prepared TSCIL benchmark archives into a portable NPZ."""

import argparse
from pathlib import Path
import pickle

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One processed dataset directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    arrays = {}
    for split in ("train", "val", "test"):
        x_path, y_path = args.source / f"x_{split}.pkl", args.source / f"state_{split}.pkl"
        if split == "val" and not x_path.exists() and not y_path.exists():
            continue
        # Only load processed pickle files that you prepared or otherwise trust.
        with x_path.open("rb") as handle:
            arrays[f"x_{split}"] = np.asarray(pickle.load(handle), dtype=np.float32)
        with y_path.open("rb") as handle:
            labels = np.asarray(pickle.load(handle)).reshape(-1)
        if (not np.issubdtype(labels.dtype, np.integer)
                and (not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all())):
            raise ValueError("Class labels must be integers")
        arrays[f"y_{split}"] = labels.astype(np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


if __name__ == "__main__":
    main()
