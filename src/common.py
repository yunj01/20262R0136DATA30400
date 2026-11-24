"""Shared utilities: seeding, data loading, validation split, evaluation, submission."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SUBMISSION_DIR = ROOT / "submissions"
STUDENT_ID = "2022320317"
TOP_K = 10
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    """Return (catalog, train, test) as lists of dicts."""
    catalog = load_json(DATA_DIR / "catalog.json")
    train = load_json(DATA_DIR / "train_gold.json")
    test = load_json(DATA_DIR / "test_queries.json")
    return catalog, train, test


def split_train_val(train, val_size=2000, seed=SEED):
    """Hold out a fixed validation set from train_gold for local Recall@10 evaluation."""
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[:val_size])
    tr = [x for i, x in enumerate(train) if i not in val_idx]
    va = [x for i, x in enumerate(train) if i in val_idx]
    return tr, va


def recall_at_k(ranked_lists, gold_ids, k=TOP_K):
    """ranked_lists: list of ranked item_id lists; gold_ids: list of correct item_ids."""
    hits = sum(gold in ranked[:k] for ranked, gold in zip(ranked_lists, gold_ids))
    return hits / len(gold_ids)


def write_submission(query_ids, ranked_lists, name="final"):
    """Write the Kaggle CSV: query_id,item_id_1,...,item_id_10 (best first)."""
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSION_DIR / f"{STUDENT_ID}_{name}.csv"
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for qid, ranked in zip(query_ids, ranked_lists):
            top = list(dict.fromkeys(ranked))[:TOP_K]   # distinct, order-preserving
            assert len(top) == TOP_K, f"{qid}: fewer than {TOP_K} distinct items"
            writer.writerow([qid] + top)
    return path
