from laya_gateway.routing.comparison import Selection, baselines, compare, write_frontier_svg
from laya_gateway.evaluation.records import Prompt


def prompt(split='validation'):
    return Prompt(prompt_id='p', task='math', split=split, dataset='x', dataset_revision='d',
                  source_split='train', source_id='1', source_revision='s', group_id='g',
                  template_fingerprint='t', prompt='What is 2+2?')


def test_offline_replay_preserves_missing_coverage(tmp_path):
    p=prompt('validation')
    selections=[Selection('p','always-small','small')]
    reports=compare([p],[],selections)
    assert reports[0]['missing_result']==1 and reports[0]['scored']==0
    assert reports[0]['total_charge_usd'] is None
    write_frontier_svg(reports,tmp_path/'plot.svg')
    assert 'Validation offline replay' in (tmp_path/'plot.svg').read_text()


def test_seeded_baseline_order_is_stable():
    p=prompt('validation')
    assert baselines([p],seed=8)==baselines([p],seed=8)
    local = baselines([p], seed=8, tiers=('small', 'medium'))
    assert len(local) == 3 and all(item.tier in {'small', 'medium'} for item in local)


def test_saved_decision_replaces_generated_baseline_once():
    from laya_gateway.routing.comparison import merge_selections
    generated=[Selection('p','always-small','small',0.)]
    saved={'status':'selected','selection':{'prompt_id':'p','policy':'always-small','tier':'small',
           'decision_charge_usd':0.,'decision_duration_ms':.1,'execution':'deterministic_local'}}
    merged=merge_selections(generated,[saved])
    assert len(merged)==1 and merged[0].decision_duration_ms==.1


def test_parse_errors_reduce_completion_rate_but_not_binary_accuracy_denominator():
    from types import SimpleNamespace

    p = prompt('validation')
    result = SimpleNamespace(prompt_id='p', tier='small', split='validation',
                             execution='real', outcome='parse_error', charge_usd=None)
    report = compare([p], [result], [Selection('p', 'always-small', 'small')])[0]
    assert report['classified_result'] == 1
    assert report['scored'] == 0
    assert report['parse_errors'] == 1
    assert report['scored_accuracy'] is None
    assert report['correct_completion_rate'] == 0


def test_comparison_reports_fallback_and_latency_even_if_answer_is_missing():
    from dataclasses import replace

    p = prompt('validation')
    second = p.model_copy(update={'prompt_id': 'other'})
    selection = Selection('p', 'nemotron-fallback', 'small', decision_duration_ms=10, used_fallback=True)
    report, = compare([p, second], [], [selection, replace(
        selection, prompt_id='other', tier='medium', decision_duration_ms=30, used_fallback=False)])
    assert report['tier_counts'] == {'small': 1, 'medium': 1, 'frontier': 0}
    assert report['fallback_selections'] == 1 and report['missing_result'] == 2
    assert report['decision_latency_samples'] == 2
    assert report['decision_p50_ms'] == 20 and report['decision_p95_ms'] == 30
