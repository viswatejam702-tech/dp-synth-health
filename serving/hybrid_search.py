"""
Synthesizer-AI: Hybrid Sparse/Dense Search Engine with RRF
==========================================================
Implements lexical/sparse retrieval + Reciprocal Rank Fusion (RRF).
When no dense embedding model/vector store is configured, reports
fallback_state honestly and NEVER disguises hash vectors as semantic embeddings.
"""

import re
import time
import math
from collections import Counter
from typing import Dict, Any, List, Optional

from serving.contracts import (
    HybridSearchDocument,
    HybridSearchHit,
    HybridSearchResponse,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _bm25_sparse_scores(query_tokens: List[str], docs: List[HybridSearchDocument]) -> List[float]:
    """Simple BM25 sparse scoring (k1=1.5, b=0.75) over candidate documents."""
    if not docs or not query_tokens:
        return [0.0] * len(docs)

    doc_tokens = [_tokenize(d.text) for d in docs]
    doc_lens = [len(t) for t in doc_tokens]
    avgdl = sum(doc_lens) / max(len(doc_lens), 1)
    n_docs = len(docs)

    df: Dict[str, int] = Counter()
    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scores: List[float] = []
    for tokens, dl in zip(doc_tokens, doc_lens):
        tf = Counter(tokens)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-6)))
            score += idf * ((tf[q] * (k1 + 1.0)) / max(denom, 1e-6))
        scores.append(round(score, 6))
    return scores


def run_hybrid_search(
    query: str,
    documents: List[HybridSearchDocument],
    metadata_filter: Optional[Dict[str, Any]] = None,
    top_k: int = 5,
    rrf_k: int = 60,
) -> HybridSearchResponse:
    t0 = time.perf_counter()

    # Apply metadata filtering first
    filtered = documents
    if metadata_filter:
        filtered = [
            d for d in documents
            if all(d.metadata.get(k) == v for k, v in metadata_filter.items())
        ]

    query_tokens = _tokenize(query)
    sparse_scores = _bm25_sparse_scores(query_tokens, filtered)

    # Sort indices by descending sparse score for ranking
    sparse_order = sorted(range(len(filtered)), key=lambda i: sparse_scores[i], reverse=True)
    sparse_rank = {idx: rank + 1 for rank, idx in enumerate(sparse_order)}

    hits: List[HybridSearchHit] = []
    for idx in sparse_order[:top_k]:
        doc = filtered[idx]
        s_score = sparse_scores[idx]
        rrf = round(1.0 / (rrf_k + sparse_rank[idx]), 6)
        hits.append(
            HybridSearchHit(
                doc_id=doc.doc_id,
                text=doc.text,
                metadata=doc.metadata,
                sparse_score=s_score,
                dense_score=None,
                rrf_score=rrf,
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return HybridSearchResponse(
        query=query,
        hits=hits,
        fusion_method="reciprocal_rank_fusion",
        model_name="bm25-lexical-only",
        model_revision="1.0",
        dimensions=None,
        latency_ms=elapsed_ms,
        fallback_state="lexical_only_no_embedding_model",
        dense_search_executed=False,
    )
