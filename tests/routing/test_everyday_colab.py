import json
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
spec = spec_from_file_location('everyday_colab', SCRIPTS / 'everyday_colab.py')
colab = module_from_spec(spec)
spec.loader.exec_module(colab)


def results_zip(tmp_path, files, name='results.zip'):
    out = tmp_path / name
    colab.write_zip(out, files, {'kind': colab.RESULTS_KIND, 'git_revision': 'abc'})
    return out


def test_zip_round_trip_verifies_every_hash(tmp_path):
    files = {'runs/a.jsonl': b'{"x": 1}\n', 'evidence/r.json': b'{}'}
    index, read = colab.read_zip(results_zip(tmp_path, files), colab.RESULTS_KIND, ('runs/', 'evidence/'))
    assert read == files and index['files']['runs/a.jsonl'] == colab.sha256(files['runs/a.jsonl'])
    with pytest.raises(ValueError, match='expected a everyday-colab-bundle'):
        colab.read_zip(tmp_path / 'results.zip', colab.BUNDLE_KIND, ('runs/',))


def test_tampered_or_unexpected_entries_are_rejected(tmp_path):
    out = results_zip(tmp_path, {'runs/a.jsonl': b'one\n'})
    with zipfile.ZipFile(out, 'a') as archive:
        archive.writestr('runs/extra.jsonl', b'not indexed')
    with pytest.raises(ValueError, match='differ from INDEX'):
        colab.read_zip(out, colab.RESULTS_KIND, ('runs/',))

    bad = tmp_path / 'bad.zip'
    with zipfile.ZipFile(bad, 'x') as archive:
        archive.writestr('runs/a.jsonl', b'changed\n')
        archive.writestr('INDEX.json', json.dumps({'kind': colab.RESULTS_KIND, 'files': {'runs/a.jsonl': colab.sha256(b'one\n')}}))
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        colab.read_zip(bad, colab.RESULTS_KIND, ('runs/',))

    for name in ('../etc/passwd', '/abs/runs/x', 'runs/../../x', 'src/evil.py'):
        assert not colab.safe_name(name, ('runs/', 'evidence/'))


def test_answer_gaps_lists_missing_prompts_and_rejects_other_models():
    manifest = [{'prompt_id': 'a'}, {'prompt_id': 'b'}]
    rows = {'small': [{'prompt_id': 'a', 'status': 'ok', 'model': 'qwen2.5:1.5b'},
                      {'prompt_id': 'b', 'status': 'error', 'model': 'qwen2.5:1.5b'}],
            'medium': [{'prompt_id': p, 'status': 'ok', 'model': 'qwen2.5:7b'} for p in 'ab']}
    assert colab.answer_gaps(manifest, rows) == {'small': ['b'], 'medium': []}
    rows['medium'][0]['model'] = 'llama3:8b'
    with pytest.raises(ValueError, match='expected qwen2.5:7b'):
        colab.answer_gaps(manifest, rows)


def test_unpack_writes_new_files_skips_identical_and_never_overwrites(tmp_path, capsys):
    root = tmp_path / 'repo'
    (root / 'runs').mkdir(parents=True)
    (root / 'runs' / 'same.jsonl').write_bytes(b'same\n')
    out = results_zip(tmp_path, {'runs/same.jsonl': b'same\n', 'runs/model/config.json': b'{}'})
    colab.main(['unpack', str(out), '--root', str(root)])
    assert (root / 'runs/model/config.json').read_bytes() == b'{}'
    assert '"source_revision": "abc"' in capsys.readouterr().out

    (root / 'runs' / 'same.jsonl').write_bytes(b'different\n')
    (root / 'runs/model/config.json').unlink()
    with pytest.raises(SystemExit, match='overwrite'):
        colab.main(['unpack', str(out), '--root', str(root)])
    assert not (root / 'runs/model/config.json').exists()  # checked before anything is written


def test_results_only_packs_runs_and_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'runs' / 'model').mkdir(parents=True)
    (tmp_path / 'runs' / 'model' / 'w.bin').write_bytes(b'w')
    (tmp_path / 'env.json').write_text(json.dumps({'gpu': 'T4', 'kind': 'overridden'}))
    colab.main(['results', '--files', 'runs/model', '--meta', 'env.json', '--output', 'out.zip'])
    index, files = colab.read_zip(tmp_path / 'out.zip', colab.RESULTS_KIND, ('runs/',))
    assert files == {'runs/model/w.bin': b'w'} and index['gpu'] == 'T4'
    (tmp_path / 'notes.txt').write_text('x')
    with pytest.raises(SystemExit, match='under runs/'):
        colab.main(['results', '--files', 'notes.txt', '--output', 'out2.zip'])


def test_pack_accepts_only_the_listed_unanswered_prompts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'runs').mkdir()
    manifest = [{'prompt_id': p} for p in ('a', 'b')]
    (tmp_path / 'runs/everyday-manifest-r.jsonl').write_text('\n'.join(json.dumps(r) for r in manifest))
    (tmp_path / 'runs/everyday-answers-small-r.jsonl').write_text('\n'.join(json.dumps(r) for r in [
        {'prompt_id': 'a', 'status': 'ok', 'model': 'qwen2.5:1.5b'},
        {'prompt_id': 'b', 'status': 'error', 'model': 'qwen2.5:1.5b', 'error': 'HTTPError: 500'}]))
    (tmp_path / 'runs/everyday-answers-medium-r.jsonl').write_text('\n'.join(
        json.dumps({'prompt_id': p, 'status': 'ok', 'model': 'qwen2.5:7b'}) for p in 'ab'))
    (tmp_path / 'runs/day2-manifest.jsonl').write_text('{}')
    (tmp_path / 'runs/t.jsonl').write_text('{}')
    monkeypatch.setattr(colab, 'git', lambda *a: b'' if a[0] == 'status' else b'rev\n' if a[0] == 'rev-parse' else b'src')
    monkeypatch.setattr(colab, 'ollama_facts', lambda url: ('0.40.16', {m: 'sha256:' + m for m in
                                                                        ('qwen2.5:1.5b', 'qwen2.5:7b', 'phi4:14b')}))
    base = ['pack', '--everyday-run', 'r', '--train-results', 'runs/t.jsonl']
    with pytest.raises(SystemExit, match='small missing 1'):
        colab.main([*base, '--output', 'runs/b1.zip'])
    with pytest.raises(SystemExit, match='do have answers'):
        colab.main([*base, '--allow-unanswered', 'b', 'a', '--output', 'runs/b2.zip'])
    colab.main([*base, '--allow-unanswered', 'b', '--output', 'runs/b3.zip'])
    index, _ = colab.read_zip(tmp_path / 'runs/b3.zip', colab.BUNDLE_KIND, ('runs/', 'scripts/'))
    assert index['unanswered'] == {'small': {'b': 'HTTPError: 500'}}


def test_cap_pack_needs_passed_rechecks_and_a_redo_for_every_cut_off_answer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'evidence').mkdir()
    models = {'small': 'qwen2.5:1.5b', 'medium': 'qwen2.5:7b'}

    def write(path, rows):
        (tmp_path / path).write_text('\n'.join(json.dumps(r) for r in rows))

    write('runs/everyday-manifest-r.jsonl', [{'prompt_id': p, 'split': split}
                                             for p, split in zip('abc', ('train','validation','test'))])
    for tier, model in models.items():  # 'b' was cut off for both tiers, 'c' only for small
        write(f'runs/everyday-answers-{tier}-r.jsonl', [
            {'prompt_id': p, 'status': 'ok', 'model': model, 'max_tokens': 256,
             'finish_reason': 'length' if p == 'b' or (p == 'c' and tier == 'small') else 'stop'} for p in 'abc'])
    write('runs/everyday-judgments-colab-r.jsonl', [{'prompt_id': 'a'}, {'prompt_id':'c'}])
    write('runs/day2-manifest.jsonl', [{'prompt_id':'benchmark-dev','split':'train'},
                                       {'prompt_id':'benchmark-heldout','split':'test'}])
    write('runs/t.jsonl', [{'prompt_id':'benchmark-dev','split':'train'}])
    monkeypatch.setattr(colab, 'git', lambda *a: b'' if a[0] == 'status' else b'rev\n' if a[0] == 'rev-parse' else b'src')
    monkeypatch.setattr(colab, 'ollama_facts', lambda url: ('0.40.16', {m: 'sha256:' + m for m in
                                                                        ('qwen2.5:1.5b', 'qwen2.5:7b', 'phi4:14b')}))
    cmd = ['pack', '--everyday-run', 'r', '--cap-run', 'cap', '--train-results', 'runs/t.jsonl']
    with pytest.raises(SystemExit, match='everyday-cap-recheck'):
        colab.main([*cmd, '--output', 'runs/b0.zip'])
    for tier in models:
        (tmp_path / f'evidence/everyday-cap-recheck-{tier}-cap.json').write_text(json.dumps(
            {'sampled': 30, 'identical': 30, 'gate': 27, 'passed': True, 'old_max_tokens': [256]}))
    redo = {'small': ['b'], 'medium': ['b']}
    for tier, model in models.items():
        write(f'runs/everyday-answers-{tier}-cap.jsonl', [
            {'prompt_id': p, 'status': 'ok', 'model': model, 'max_tokens': 512, 'finish_reason': 'stop'} for p in redo[tier]])
    with pytest.raises(SystemExit, match='small missing 1'):  # small 'c' was cut off and is not redone yet
        colab.main([*cmd, '--output', 'runs/b1.zip'])
    write('runs/everyday-answers-small-cap.jsonl', [
        {'prompt_id': p, 'status': 'ok', 'model': 'qwen2.5:1.5b', 'max_tokens': 512, 'finish_reason': 'stop'} for p in 'bc'])
    colab.main([*cmd, '--output', 'runs/b2.zip'])
    index, files = colab.read_zip(tmp_path / 'runs/b2.zip', colab.BUNDLE_KIND, ('runs/', 'scripts/'))
    assert index['everyday_run'] == 'cap' and index['manifest_run'] == 'r' and index['answer_max_tokens'] == 512
    assert index['redo_counts'] == {'small': 2, 'medium': 1} and index['mac_judgments'] is None
    assert index['answers'] == ['runs/everyday-answers-small-cap.jsonl', 'runs/everyday-answers-medium-cap.jsonl']
    assert {'runs/everyday-judgments-colab-r.jsonl', 'runs/everyday-answers-small-r.jsonl'} <= set(files)
    colab.main([*cmd, '--development-only', '--output', 'runs/dev.zip'])
    index, files = colab.read_zip(tmp_path / 'runs/dev.zip', colab.BUNDLE_KIND, ('runs/', 'scripts/'))
    assert index['development_only'] and index['prompts'] == 2
    assert index['redo_counts'] == {'small':1,'medium':1}
    jsonl = (json.loads(line) for name, data in files.items() if name.endswith('.jsonl')
             for line in data.splitlines())
    assert not any(row['prompt_id'] in {'c','benchmark-heldout'} for row in jsonl)
