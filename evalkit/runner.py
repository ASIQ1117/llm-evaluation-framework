"""Evaluate recorded model responses without network calls or API keys."""
import math
from statistics import mean
from decimal import Decimal, InvalidOperation
from evalkit.metrics import exact_match, token_f1, retrieval_metrics


def evaluate(cases: list[dict], k: int = 3) -> dict:
    if not cases or k < 1:
        raise ValueError('Nonempty cases and positive k required')
    rows = []
    seen = set()
    for case in cases:
        case_id = case['id']
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError('Case IDs must be unique nonempty strings')
        seen.add(case_id)
        answer, reference = case['answer'], case['reference']
        if not isinstance(answer, str) or not isinstance(reference, str) or not reference.strip():
            raise ValueError('Answer and nonempty reference must be strings')
        latency = case['latency_ms']
        if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            raise ValueError('Invalid latency')
        try:
            cost = Decimal(str(case['cost_usd']))
        except InvalidOperation as exc:
            raise ValueError('Invalid cost') from exc
        if not cost.is_finite() or cost < 0:
            raise ValueError('Invalid cost')
        retrieved, relevant = case['retrieved_ids'], case['relevant_ids']
        if not all(isinstance(v, list) and all(isinstance(x, str) and x for x in v) for v in (retrieved, relevant)):
            raise ValueError('Expected lists of nonempty document IDs')
        rows.append({'id': case_id, 'exact_match': exact_match(answer, reference),
                     'token_f1': token_f1(answer, reference), **retrieval_metrics(retrieved, relevant, k),
                     'latency_ms': latency, 'cost_usd': str(cost)})
    latencies = sorted(r['latency_ms'] for r in rows)
    aggregate = {key: mean(r[key] for r in rows) for key in ('exact_match','token_f1','recall_at_k','mrr_at_k','latency_ms')}
    aggregate['p95_latency_ms'] = latencies[math.ceil(.95*len(rows))-1]
    aggregate['total_cost_usd'] = str(sum((Decimal(r['cost_usd']) for r in rows), Decimal(0)))
    return {'schema_version': 1, 'k': k, 'count': len(rows), 'aggregate': aggregate, 'cases': rows}


def regressions(current: dict, baseline: dict, tolerance: float = 0.0) -> list[str]:
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError('Tolerance must be between zero and one')
    if current['schema_version'] != baseline['schema_version'] or current['k'] != baseline['k'] or sorted(r['id'] for r in current['cases']) != sorted(r['id'] for r in baseline['cases']):
        raise ValueError('Compare reports on identical case IDs, schema and k')
    return [m for m in ('exact_match','token_f1','recall_at_k','mrr_at_k')
            if baseline['aggregate'][m] - current['aggregate'][m] > tolerance + 1e-12]
