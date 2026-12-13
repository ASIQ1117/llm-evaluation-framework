"""Deterministic reference-based evaluation metrics, not semantic judges."""
import re
from collections import Counter


def tokens(text: str) -> list[str]:
    return re.findall(r'\w+', text.casefold())


def exact_match(answer: str, reference: str) -> float:
    return float(tokens(answer) == tokens(reference))


def token_f1(answer: str, reference: str) -> float:
    a, b = tokens(answer), tokens(reference)
    if not a or not b:
        return float(a == b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def retrieval_metrics(retrieved: list[str], relevant: list[str], k: int) -> dict:
    if k < 1 or not relevant:
        raise ValueError('Positive k and at least one relevant ID required')
    target = set(relevant)
    top = retrieved[:k]
    return {'recall_at_k': len(set(top) & target) / len(target),
            'mrr_at_k': next((1 / rank for rank, doc in enumerate(top, 1) if doc in target), 0.0)}
