"""Stage 1: BM25 + fine-tuned bi-encoder hybrid retrieval -> top-N candidates per instance.

Scores are z-normalized per query over the whole catalog and mixed:
    hybrid = w * z(bm25) + (1 - w) * z(dense)
"""
import numpy as np

from bm25 import BM25, topk_indices
from common import TOP_K, recall_at_k
from dense import DEVICE, encode, load_encoder
from text import item_text, query_text

CHUNK = 2000
DENSE_QUERY_MAX_WORDS = 60   # per-review word cap for the dense query (see README)


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)


class HybridRetriever:
    def __init__(self, catalog, encoder_path, bm25_params=(1.5, 1.0)):
        import torch
        self.item_ids = [c["item_id"] for c in catalog]
        texts = [item_text(c) for c in catalog]
        self.bm25 = BM25(*bm25_params).fit(texts)
        # One or more bi-encoders (comma-separated paths); their z-scored dense scores are averaged.
        self.encoders = [load_encoder(p, max_seq_length=384) for p in str(encoder_path).split(",")]
        self.doc_embs = [torch.from_numpy(encode(e, texts, max_seq_length=384)).to(DEVICE) for e in self.encoders]

    def score_chunks(self, instances):
        """Yield (start, bm25 [c, N], dense [c, N]) score matrices."""
        import torch
        queries = [query_text(x, DENSE_QUERY_MAX_WORDS) for x in instances]
        q_embs = [encode(e, queries, max_seq_length=384) for e in self.encoders]
        for start in range(0, len(instances), CHUNK):
            batch = instances[start:start + CHUNK]
            bm = self.bm25.score([query_text(x) for x in batch], binary=False)
            de = 0
            for q_emb, d_emb in zip(q_embs, self.doc_embs):
                q = torch.from_numpy(q_emb[start:start + CHUNK]).to(DEVICE)
                de = de + zscore((q @ d_emb.T).float().cpu().numpy())
            yield start, bm, de / len(self.encoders)

    def candidates(self, instances, w, n=100, exclude_mask=None):
        """Top-n item indices and their hybrid scores for each instance."""
        idx_all, sc_all = [], []
        for _, bm, de in self.score_chunks(instances):
            s = w * zscore(bm) + (1 - w) * zscore(de)
            idx = topk_indices(s, n, exclude_mask)
            idx_all.append(idx)
            sc_all.append(np.take_along_axis(s, idx, axis=1))
        return np.concatenate(idx_all), np.concatenate(sc_all)


def tune_weight(retriever, val, weights=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0)):
    """Pick the BM25 weight w maximizing validation Recall@10."""
    gold = [x["item_id"] for x in val]
    ids = retriever.item_ids
    hits = {w: [] for w in weights}
    for _, bm, de in retriever.score_chunks(val):
        zb, zd = zscore(bm), zscore(de)
        for w in weights:
            top = topk_indices(w * zb + (1 - w) * zd, TOP_K)
            hits[w].extend([[ids[j] for j in row] for row in top])
    results = {w: recall_at_k(hits[w], gold) for w in weights}
    for w, r in results.items():
        print(f"[VAL] hybrid w_bm25={w:.1f}: Recall@10 = {r:.4f}")
    return max(results, key=results.get), results
