"""Average LambdaRank runs: per-query z-scored scores of several tags -> a new tag.

Used for the final submission: xlE3Bm = mean of xlE3B (300 rounds) and xlE3Bs (150 rounds).
Usage: python avg_ltr.py OUT_TAG TAG1 TAG2 [...]   (e.g. python avg_ltr.py xlE3Bm xlE3B xlE3Bs)
"""
import sys

import numpy as np

from common import OUTPUT_DIR


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def main():
    out, tags = sys.argv[1], sys.argv[2:]
    for p in ("v7", "v8"):
        for s in ("ltr_oof_valA", "ltr_oof_valB", "ltr_oof_valA3", "ltr_test"):
            avg = np.mean([z(np.load(OUTPUT_DIR / f"{p}{t}_{s}.npy")) for t in tags], 0).astype(np.float32)
            np.save(OUTPUT_DIR / f"{p}{out}_{s}.npy", avg)
            print("Saved", f"{p}{out}_{s}.npy")


if __name__ == "__main__":
    main()
