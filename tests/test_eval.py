import copy
import json
from pathlib import Path
import pytest
from evalkit.metrics import exact_match, token_f1, retrieval_metrics
from evalkit.runner import evaluate, regressions

CASES = json.loads((Path(__file__).parents[1] / 'examples/cases.json').read_text())


def test_exact():
    assert exact_match('PARIS!', 'Paris') == 1
    assert exact_match('Rome', 'Paris') == 0


def test_f1():
    assert token_f1('a a b', 'a b') == pytest.approx(.8)
    assert token_f1('', 'a') == 0


def test_retrieval_duplicates():
    assert retrieval_metrics(['a','a','b'], ['a','b'], 2) == {'recall_at_k':.5,'mrr_at_k':1}


def test_retrieval_rank():
    assert retrieval_metrics(['x','a'], ['a'], 2)['mrr_at_k'] == .5
    assert retrieval_metrics(['x','a'], ['a'], 1)['recall_at_k'] == 0


def test_aggregate():
    report = evaluate(CASES)
    assert report['count'] == 3
    assert report['aggregate']['total_cost_usd'] == '0.0006'
    assert report['aggregate']['p95_latency_ms'] == 240
    assert report['aggregate']['recall_at_k'] == pytest.approx(2/3)


@pytest.mark.parametrize('key,value',[('latency_ms',-1),('cost_usd','NaN'),('cost_usd','-1'),('relevant_ids',[]),('reference','')])
def test_invalid(key,value):
    bad = copy.deepcopy(CASES)
    bad[0][key] = value
    with pytest.raises(ValueError):
        evaluate(bad)


def test_duplicate_case():
    with pytest.raises(ValueError):
        evaluate([CASES[0],CASES[0]])


def test_regression():
    baseline = evaluate(CASES)
    changed = copy.deepcopy(CASES)
    changed[0]['answer'] = 'wrong'
    assert regressions(evaluate(changed), baseline) == ['exact_match','token_f1']
    assert regressions(evaluate(changed), baseline, .34) == []


def test_mismatched_dataset():
    with pytest.raises(ValueError):
        regressions(evaluate(CASES[:1]), evaluate(CASES))
