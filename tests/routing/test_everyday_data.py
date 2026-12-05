import gzip
import json
from argparse import Namespace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'


def load(name):
    spec = spec_from_file_location(name, SCRIPTS / f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ds = load('everyday_dataset')
lab = load('everyday_label')


def write_sources(tmp_path):
    dolly = tmp_path / 'dolly.jsonl'
    rows = [{'instruction': f'Question {i}?', 'context': 'Some passage.' if i % 2 else '', 'response': f'Answer {i}.',
             'category': 'open_qa' if i < 6 else 'summarization'} for i in range(10)]
    rows.append({'instruction': 'x' * 50, 'context': 'y' * 5000, 'response': 'long', 'category': 'open_qa'})
    dolly.write_text('\n'.join(json.dumps(r) for r in rows))
    oasst = tmp_path / 'oasst.jsonl.gz'
    msgs = [
        {'message_id': 'm1', 'message_tree_id': 't1', 'parent_id': None, 'lang': 'en', 'text': 'How do magnets work?',
         'deleted': False, 'review_result': True, 'detoxify': {'toxicity': 0.01}},
        {'message_id': 'm2', 'message_tree_id': 't2', 'parent_id': None, 'lang': 'en', 'text': 'how do  MAGNETS work?',
         'deleted': False, 'review_result': True, 'detoxify': None},
        {'message_id': 'm3', 'message_tree_id': 't3', 'parent_id': 'm1', 'lang': 'en', 'text': 'reply',
         'deleted': False, 'review_result': True},
        {'message_id': 'm4', 'message_tree_id': 't4', 'parent_id': None, 'lang': 'es', 'text': 'Hola',
         'deleted': False, 'review_result': True},
        {'message_id': 'm5', 'message_tree_id': 't5', 'parent_id': None, 'lang': 'en', 'text': 'rude',
         'deleted': False, 'review_result': True, 'detoxify': {'toxicity': 0.9}},
        {'message_id': 'm6', 'message_tree_id': 't6', 'parent_id': None, 'lang': 'en', 'text': 'Plan a trip to Peru',
         'deleted': False, 'review_result': True},
    ]
    with gzip.open(oasst, 'wt') as stream:
        stream.write('\n'.join(json.dumps(m) for m in msgs))
    casual = tmp_path / 'casual.json'
    casual.write_text(json.dumps({'version': 'casual-test', 'groups': {'greeting': [['hi', 'hello'], ['good morning']]}}))
    return dolly, oasst, casual


def test_build_mixes_sources_with_group_consistent_splits(tmp_path):
    rows = ds.build(*write_sources(tmp_path), per_category=3, oasst_count=10, max_chars=500)
    by_source = {}
    for r in rows:
        by_source.setdefault(r['source'], []).append(r)
    assert len(by_source['dolly']) == 6  # 3 per category; the over-long row is dropped
    assert {r['category'] for r in by_source['dolly']} == {'open_qa', 'summarization'}
    assert all(r['reference'].startswith('Answer') for r in by_source['dolly'])
    with_context = [r for r in by_source['dolly'] if int(r['source_id']) % 2]
    assert all(r['prompt'].endswith('\n\nSome passage.') for r in with_context)
    # oasst: English roots only, duplicates (after normalising) and toxic messages removed.
    assert sorted(r['source_id'] for r in by_source['oasst1']) == ['m1', 'm6']
    casual = by_source['casual']
    assert sorted(r['prompt'] for r in casual) == ['good morning', 'hello', 'hi']
    hi, hello = (next(r for r in casual if r['prompt'] == t) for t in ('hi', 'hello'))
    assert hi['group_id'] == hello['group_id'] and hi['split'] == hello['split']
    assert all(r['split'] == ds.split_of(r['group_id']) for r in rows)
    assert len({r['prompt_id'] for r in rows}) == len(rows)
    assert all(r['task'] == 'everyday' and r['prompt_id'].startswith('everyday:') for r in rows)


def test_build_is_deterministic_and_splits_are_roughly_70_15_15(tmp_path):
    sources = write_sources(tmp_path)
    assert ds.build(*sources, per_category=3, oasst_count=10) == ds.build(*sources, per_category=3, oasst_count=10)
    splits = [ds.split_of(f'g{i}') for i in range(4000)]
    assert 0.67 < splits.count('train') / 4000 < 0.73
    assert 0.12 < splits.count('test') / 4000 < 0.18


def test_judge_prompt_shows_reference_only_when_present_and_parses_scores():
    with_ref = lab.judge_messages('Q?', 'A.', 'Ref.', 256)
    assert 'Reference answer' in with_ref[1]['content'] and '256 tokens' in with_ref[1]['content']
    assert 'Reference answer' not in lab.judge_messages('Q?', 'A.', None, 256)[1]['content']
    assert lab.parse_judgment('{"reason": "fine", "score": 4}') == (4, 'fine')
    for bad in ('{"score": 7}', '{"score": "4"}', 'not json'):
        with pytest.raises((ValueError, KeyError)):
            lab.parse_judgment(bad)


MANIFEST = [{'prompt_id': 'everyday:casual:a', 'split': 'train', 'category': 'greeting', 'prompt': 'hi'},
            {'prompt_id': 'everyday:dolly:1', 'split': 'test', 'category': 'open_qa', 'prompt': 'Q?', 'reference': 'R'},
            {'prompt_id': 'everyday:oasst1:x', 'split': 'validation', 'category': 'oasst', 'prompt': 'boom'}]


def test_generate_and_judge_append_resume_and_record_failures(tmp_path):
    calls = []

    def fake_post(url, payload, timeout):
        calls.append((url, payload))
        if url.endswith('/v1/chat/completions'):
            if payload['messages'][0]['content'] == 'boom':
                raise TimeoutError('slow')
            return {'choices': [{'message': {'content': 'Hello!'}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 2}}
        score = 2 if 'Reference answer' in payload['messages'][1]['content'] else 5
        return {'message': {'content': json.dumps({'reason': 'r', 'score': score})}}

    out = tmp_path / 'small.jsonl'
    gen = Namespace(output=out, tier='small', model='m-small', max_tokens=256, url='u', timeout=1)
    lab.generate(gen, MANIFEST, post=fake_post)
    rows = lab.read_jsonl(out)
    assert [r['status'] for r in rows] == ['ok', 'ok', 'error']
    assert calls[0][1]['temperature'] == 0 and calls[0][1]['max_tokens'] == 256
    calls.clear()
    lab.generate(gen, MANIFEST, post=fake_post)  # resume: only the failed prompt is retried
    assert [c[1]['messages'][0]['content'] for c in calls] == ['boom']

    judged = tmp_path / 'judged.jsonl'
    jargs = Namespace(output=judged, answers=[out], judge_model='judge', num_ctx=4096, url='u', timeout=1)
    lab.judge(jargs, MANIFEST, post=fake_post)
    scores = {r['prompt_id']: r['score'] for r in lab.read_jsonl(judged)}
    assert scores == {'everyday:casual:a': 5, 'everyday:dolly:1': 2}
    request = calls[-1][1]
    assert request['format'] == lab.SCHEMA and request['options']['temperature'] == 0
    calls.clear()
    lab.judge(jargs, MANIFEST, post=fake_post)
    assert calls == []


def test_parallel_judge_grades_each_answer_once_and_records_host(tmp_path):
    import threading
    answers = tmp_path / 'answers.jsonl'
    rows = [{'status': 'ok', 'prompt_id': f'everyday:casual:{i}', 'split': 'train', 'tier': tier, 'model': tier,
             'answer': 'Hi', 'max_tokens': 256} for i in range(20) for tier in ('small', 'medium')]
    answers.write_text('\n'.join(json.dumps(r) for r in rows))
    manifest = [{'prompt_id': f'everyday:casual:{i}', 'split': 'train', 'prompt': 'hi'} for i in range(20)]
    active, peak, lock = [0], [0], threading.Lock()

    def fake_post(url, payload, timeout):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        threading.Event().wait(0.01)
        with lock:
            active[0] -= 1
        return {'message': {'content': json.dumps({'reason': 'r', 'score': 5})}}

    judged = tmp_path / 'judged.jsonl'
    jargs = Namespace(output=judged, answers=[answers], judge_model='judge', num_ctx=4096, url='u', timeout=1,
                      workers=4, host='colab-test')
    lab.judge(jargs, manifest, post=fake_post)
    out = lab.read_jsonl(judged)
    assert sorted((r['prompt_id'], r['tier']) for r in out) == sorted((r['prompt_id'], r['tier']) for r in rows)
    assert all(r['judge_host'] == 'colab-test' and r['judge_workers'] == 4 for r in out)
    assert 1 < peak[0] <= 4
    lab.judge(jargs, manifest, post=lambda *a: pytest.fail('nothing left to grade'))


def test_judge_rejects_zero_workers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'm.jsonl').write_text(json.dumps(MANIFEST[0]))
    with pytest.raises(SystemExit):
        lab.main(['judge', '--manifest', 'm.jsonl', '--answers', 'a.jsonl', '--output', 'runs/j.jsonl', '--workers', '0'])


def test_labels_apply_pass_score_and_keep_test_separate(tmp_path):
    judgments = tmp_path / 'j.jsonl'
    common = {'status': 'ok', 'judge_model': 'judge', 'judge_prompt_version': lab.PROMPT_VERSION}
    rows = [dict(common, prompt_id='everyday:casual:a', split='train', tier='small', model='s', score=4),
            dict(common, prompt_id='everyday:casual:a', split='train', tier='medium', model='m', score=3),
            dict(common, prompt_id='everyday:dolly:1', split='test', tier='small', model='s', score=5),
            dict(common, prompt_id='everyday:dolly:1', split='test', tier='medium', model='m', score=5),
            dict(common, prompt_id='everyday:oasst1:x', split='validation', tier='small', model='s', score=5)]
    judgments.write_text('\n'.join(json.dumps(r) for r in rows))
    args = Namespace(judgments=judgments, tiers=['small', 'medium'], pass_score=4, max_judge_prompt_tokens=4000,
                     output=tmp_path / 'labels.jsonl', test_output=tmp_path / 'labels-test.jsonl')
    lab.labels(args, MANIFEST)
    main = lab.read_jsonl(args.output)
    assert {(r['tier'], r['outcome']) for r in main} == {('small', 'correct'), ('medium', 'incorrect')}
    assert all(r['split'] == 'train' and r['task'] == 'everyday' for r in main)  # incomplete oasst row skipped
    assert {r['split'] for r in lab.read_jsonl(args.test_output)} == {'test'}


def test_outputs_must_stay_under_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'm.jsonl').write_text(json.dumps(MANIFEST[0]))
    with pytest.raises(SystemExit):
        lab.main(['generate', '--manifest', 'm.jsonl', '--tier', 'small', '--model', 'x', '--output', 'out.jsonl'])


def test_resume_ignores_an_incomplete_last_line_only(tmp_path):
    path = tmp_path / 'a.jsonl'
    path.write_text('{"prompt_id": "a"}\n{"prompt_id": "b"')
    assert lab.read_jsonl(path) == [{'prompt_id': 'a'}]
    path.write_text('{"prompt_id": "a"\n{"prompt_id": "b"}\n')
    with pytest.raises(ValueError):
        lab.read_jsonl(path)


def test_append_after_interruption_starts_on_a_clean_line(tmp_path):
    path = tmp_path / 'a.jsonl'
    path.write_text('{"prompt_id": "a"}\n{"prompt_id": "b"')
    with lab.open_for_append(path) as stream:
        stream.write('{"prompt_id": "c"}\n')
    assert lab.read_jsonl(path) == [{'prompt_id': 'a'}, {'prompt_id': 'c'}]


def answer_row(pid, tier, finish, text='A', max_tokens=256, split='train'):
    return {'status': 'ok', 'prompt_id': pid, 'split': split, 'tier': tier, 'model': f'm-{tier}', 'answer': text,
            'finish_reason': finish, 'max_tokens': max_tokens, 'completion_tokens': 3}


def test_generate_redoes_only_answers_that_hit_the_cap(tmp_path):
    old = tmp_path / 'old.jsonl'
    old.write_text('\n'.join(json.dumps(r) for r in [
        answer_row('everyday:casual:a', 'small', 'stop'), answer_row('everyday:dolly:1', 'small', 'length'),
        answer_row('everyday:dolly:1', 'medium', 'length')]))
    sent = []

    def fake_post(url, payload, timeout):
        sent.append(payload)
        return {'choices': [{'message': {'content': 'Full'}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 9}}

    out = tmp_path / 'new.jsonl'
    args = Namespace(output=out, tier='small', model='m-small', max_tokens=512, url='u', timeout=1, redo_truncated=old)
    lab.generate(args, MANIFEST, post=fake_post)
    assert [p['messages'][0]['content'] for p in sent] == ['Q?'] and sent[0]['max_tokens'] == 512
    (row,) = lab.read_jsonl(out)
    assert row['prompt_id'] == 'everyday:dolly:1' and row['redo_of'] == {'file': 'old.jsonl', 'max_tokens': 256}


def test_recheck_gate_compares_finished_answers_under_the_new_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest = [{'prompt_id': f'p{i}', 'split': 'train', 'prompt': f'q{i}'} for i in range(40)]
    old = tmp_path / 'old.jsonl'
    old.write_text('\n'.join(json.dumps(answer_row(f'p{i}', 'small', 'stop' if i < 35 else 'length', text=f'a{i}'))
                             for i in range(40)))
    (tmp_path / 'm.jsonl').write_text('\n'.join(json.dumps(r) for r in manifest))
    differ = set()

    def fake_post(url, payload, timeout):
        i = payload['messages'][0]['content'][1:]
        assert payload['max_tokens'] == 512 and int(i) < 35  # only answers that finished are rechecked
        text = 'changed' if f'p{i}' in differ else f'a{i}'
        return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 3}}

    monkeypatch.setattr(lab.recheck, '__defaults__', (fake_post,))  # never reach a real server
    base = ['recheck', '--manifest', 'm.jsonl', '--answers', str(old), '--tier', 'small', '--model', 'm-small',
            '--max-tokens', '512']
    lab.main([*base, '--output', 'evidence/ok.json'])
    report = json.loads((tmp_path / 'evidence/ok.json').read_text())
    assert report['passed'] and report['identical'] == 30 and report['eligible'] == 35
    assert 'answer' not in json.dumps(report['answers_compared'][0]).replace('answers', '')  # no answer text

    differ.update(c['prompt_id'] for c in report['answers_compared'][:4])
    with pytest.raises(SystemExit, match='26/30 identical'):
        lab.main([*base, '--output', 'evidence/fail.json'])
    assert json.loads((tmp_path / 'evidence/fail.json').read_text())['passed'] is False
    with pytest.raises(SystemExit):
        lab.main([*base, '--output', 'runs/elsewhere.json'])
    with pytest.raises(SystemExit, match='must exceed'):
        lab.main([*base[:-1], '256', '--output', 'evidence/x.json'])


def test_labels_replace_cut_off_grades_and_drop_prompts_without_a_redo(tmp_path):
    common = {'status': 'ok', 'judge_model': 'judge', 'judge_prompt_version': lab.PROMPT_VERSION}
    old_answers = tmp_path / 'old-small.jsonl'
    old_answers.write_text('\n'.join(json.dumps(r) for r in [
        answer_row('everyday:casual:a', 'small', 'length'), answer_row('everyday:dolly:1', 'small', 'length',
                                                                       split='test')]))
    old = tmp_path / 'old.jsonl'
    old.write_text('\n'.join(json.dumps(dict(common, prompt_id=p, split=s, tier=t, model=t, score=2))
                             for p, s in (('everyday:casual:a', 'train'), ('everyday:dolly:1', 'test'))
                             for t in ('small', 'medium')))
    new = tmp_path / 'new.jsonl'
    new.write_text(json.dumps(dict(common, prompt_id='everyday:casual:a', split='train', tier='small', model='small',
                                   score=5, answer_max_tokens=512)))
    args = Namespace(judgments=[old, new], redo_truncated=[old_answers], tiers=['small', 'medium'], pass_score=4,
                     max_judge_prompt_tokens=4000,
                     output=tmp_path / 'labels.jsonl', test_output=tmp_path / 'labels-test.jsonl')
    lab.labels(args, MANIFEST)
    rows = {r['tier']: r for r in lab.read_jsonl(args.output)}
    assert rows['small']['outcome'] == 'correct' and rows['small']['answer_max_tokens'] == 512
    assert rows['small']['judgments_file'] == 'new.jsonl' and rows['medium']['judgments_file'] == 'old.jsonl'
    assert lab.read_jsonl(args.test_output) == []  # cut off, never redone: left out, not kept at the old grade


def test_labels_drop_a_grade_whose_judge_input_filled_the_context(tmp_path):
    common = {'status': 'ok', 'judge_model': 'judge', 'judge_prompt_version': lab.PROMPT_VERSION, 'score': 5}
    judgments = tmp_path / 'j.jsonl'
    judgments.write_text('\n'.join(json.dumps(dict(common, prompt_id='everyday:casual:a', split='train', tier=t, model=t,
                                                   judge_prompt_tokens=n)) for t, n in (('small', 900), ('medium', 4096))))
    args = Namespace(judgments=[judgments], tiers=['small', 'medium'], pass_score=4, max_judge_prompt_tokens=4000,
                     output=tmp_path / 'labels.jsonl', test_output=tmp_path / 'labels-test.jsonl')
    lab.labels(args, MANIFEST)
    assert lab.read_jsonl(args.output) == []
