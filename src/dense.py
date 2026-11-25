"""Dense (bi-encoder) retrieval utilities."""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from bm25 import topk_indices

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder(name_or_path, max_seq_length=256):
    model = SentenceTransformer(str(name_or_path), device=DEVICE)
    model.max_seq_length = max_seq_length
    if DEVICE == "cuda":
        model.half()
    return model


def encode(model, texts, batch_size=128, max_seq_length=None):
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length
    emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                       show_progress_bar=True, normalize_embeddings=False)
    return emb.astype(np.float32)


def dense_scores(q_emb, d_emb, chunk=2000):
    """Yield (start, [chunk, n_docs] dot-product scores) on GPU to keep memory bounded."""
    d = torch.from_numpy(d_emb).to(DEVICE)
    for start in range(0, len(q_emb), chunk):
        q = torch.from_numpy(q_emb[start:start + chunk]).to(DEVICE)
        yield start, (q @ d.T).float().cpu().numpy()


def dense_topk(q_emb, d_emb, k, exclude_mask=None):
    out = []
    for _, s in dense_scores(q_emb, d_emb):
        out.append(topk_indices(s, k, exclude_mask))
    return np.concatenate(out)
