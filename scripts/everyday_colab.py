"""Move everyday-router work between the Mac and a Colab GPU (docs/EVERYDAY_ROUTER_DATA.md, "Colab").

The Mac answers every prompt with both local models (as the CLI serves them); Colab grades the answers
with the judge and retrains the router; the Mac packages and evaluates the result.

  pack     Mac: zip the committed scripts, the everyday manifest, both models' answers, the Mac pilot
           grades (for a Mac-vs-Colab judge agreement check) and the benchmark train inputs, with a
           SHA-256 for every file and the Mac's Ollama version and model digests. Refuses unless every
           manifest prompt has an answer from both tiers, apart from prompts named in --allow-unanswered
           (each must really be unanswered; its last error is recorded and the labels step skips it).
           With --cap-run (output-cap experiment, docs/DECISIONS.md 2026-12-05) the bundle instead
           carries the redone answers of that run, which must cover every answer that hit the old cap,
           plus the old answers and their Colab grades: unchanged answers keep those grades, and the
           notebook re-grades 60 of them as its agreement gate. Refuses unless both reuse rechecks
           (evidence/everyday-cap-recheck-<tier>-<cap run>.json) passed.
  results  Colab: zip the files the notebook produced (runs/ and evidence/ only) the same way.
  unpack   Mac: verify every hash, then write files under runs/ and evidence/. Never overwrites a
           different file; an identical file is skipped.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

SCRIPTS = ['scripts/everyday_label.py', 'scripts/everyday_colab.py', 'scripts/distilbert_success_sweep.py',
           'scripts/laya_vega_fit_experiment.py', 'scripts/laya_vega_head_sweep.py', 'scripts/risk_coverage.py',
           'scripts/fetch_distilbert_model.sh', 'scripts/hf_fetch_lib.sh']
TIER_MODELS = {'small': 'qwen2.5:1.5b', 'medium': 'qwen2.5:7b'}
BUNDLE_KIND, RESULTS_KIND = 'everyday-colab-bundle', 'everyday-colab-results'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode()


def safe_name(name, prefixes):
    parts = PurePosixPath(name).parts
    return not PurePosixPath(name).is_absolute() and '..' not in parts and name.startswith(tuple(prefixes))


def write_zip(output, files, meta):
    """files: {zip path: bytes}. INDEX.json lists every file's SHA-256 next to `meta`."""
    index = dict(meta, files={name: sha256(data) for name, data in sorted(files.items())})
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
        archive.writestr('INDEX.json', json.dumps(index, indent=1, sort_keys=True) + '\n')
    return index


def read_zip(path, kind, prefixes):
    with zipfile.ZipFile(path) as archive:
        index = json.loads(archive.read('INDEX.json'))
        if index.get('kind') != kind:
            raise ValueError(f'expected a {kind} zip, got {index.get("kind")!r}')
        names = set(archive.namelist()) - {'INDEX.json'}
        if names != set(index['files']):
            raise ValueError('zip contents differ from INDEX.json')
        files = {}
        for name in sorted(names):
            if not safe_name(name, prefixes):
                raise ValueError(f'unexpected path in zip: {name}')
            data = archive.read(name)
            if sha256(data) != index['files'][name]:
                raise ValueError(f'SHA-256 mismatch: {name}')
            files[name] = data
    return index, files


def answer_gaps(manifest, answer_rows):
    """Prompt ids without an ok answer, per tier, and rows from an unexpected model."""
    ids = {r['prompt_id'] for r in manifest}
    gaps = {}
    for tier, rows in answer_rows.items():
        ok = {r['prompt_id'] for r in rows if r.get('status') == 'ok'}
        gaps[tier] = sorted(ids - ok)
        wrong = {r['model'] for r in rows if r.get('status') == 'ok' and r['model'] != TIER_MODELS[tier]}
        if wrong:
            raise ValueError(f'{tier} answers come from {sorted(wrong)}, expected {TIER_MODELS[tier]}')
    return gaps


def cut_off(rows):
    """Prompt ids whose ok answer stopped at its output cap."""
    return {r['prompt_id'] for r in rows if r.get('status') == 'ok' and r.get('finish_reason') == 'length'}


def git(*args):
    return subprocess.run(['git', *args], check=True, capture_output=True).stdout


def ollama_facts(url):
    with urllib.request.urlopen(f'{url}/api/version', timeout=10) as response:
        version = json.loads(response.read())['version']
    with urllib.request.urlopen(f'{url}/api/tags', timeout=10) as response:
        digests = {m['name']: m['digest'] for m in json.loads(response.read())['models']}
    return version, digests


def pack(args):
    run, cap_run = args.everyday_run, args.cap_run
    manifest_path = Path(f'runs/everyday-manifest-{run}.jsonl')
    base_answers = {tier: Path(f'runs/everyday-answers-{tier}-{run}.jsonl') for tier in TIER_MODELS}
    answers = ({tier: Path(f'runs/everyday-answers-{tier}-{cap_run}.jsonl') for tier in TIER_MODELS}
               if cap_run else base_answers)
    manifest = read_jsonl(manifest_path)
    if args.development_only:
        manifest = [row for row in manifest if row['split'] in ('train', 'validation')]
        if not manifest:
            raise ValueError('development bundle requires train or validation prompts')
    manifest_ids = {row['prompt_id'] for row in manifest}

    def everyday_rows(path):
        rows = read_jsonl(path) if path.exists() else []
        return [row for row in rows if row['prompt_id'] in manifest_ids] if args.development_only else rows

    rows = {tier: everyday_rows(path) for tier, path in answers.items()}
    cap_meta = {}
    if cap_run:
        rechecks = {tier: Path(f'evidence/everyday-cap-recheck-{tier}-{cap_run}.json') for tier in TIER_MODELS}
        failed = [t for t, path in rechecks.items() if not (path.exists() and json.loads(path.read_text())['passed'])]
        if failed:
            raise SystemExit(f'run `make everyday-cap-recheck` first; no passed reuse recheck for {failed}')
        caps = {r['max_tokens'] for rs in rows.values() for r in rs if r.get('status') == 'ok'}
        if len(caps) != 1:
            raise SystemExit(f'redone answers must share one cap; found {sorted(caps)}')
        redo = {tier: cut_off(everyday_rows(path)) for tier, path in base_answers.items()}
        manifest_for_gaps = {tier: [r for r in manifest if r['prompt_id'] in redo[tier]] for tier in TIER_MODELS}
        gaps = {tier: answer_gaps(manifest_for_gaps[tier], {tier: rows[tier]})[tier] for tier in TIER_MODELS}
        recheck = {t: json.loads(p.read_text()) for t, p in rechecks.items()}
        cap_meta = {'manifest_run': run, 'answer_max_tokens': caps.pop(), 'base_answers': [p.as_posix() for p in base_answers.values()],
                    'base_judgments': args.base_judgments.as_posix(), 'redo_counts': {t: len(ids) for t, ids in redo.items()},
                    'recheck': {t: {k: r[k] for k in ('sampled', 'identical', 'gate', 'passed', 'old_max_tokens')}
                                for t, r in recheck.items()}}
    else:
        gaps = answer_gaps(manifest, rows)
    missing = {pid for ids in gaps.values() for pid in ids}
    allowed = set(args.allow_unanswered)
    if missing - allowed:
        raise SystemExit(f'answers incomplete; finish `make {"everyday-cap-answers" if cap_run else "everyday-answers"}` first: '
                         + ', '.join(f'{tier} missing {len(ids)}' for tier, ids in gaps.items()))
    if allowed - missing:
        raise SystemExit(f'--allow-unanswered lists prompts that do have answers: {sorted(allowed - missing)}')
    unanswered = {tier: {pid: next((r.get('error') for r in reversed(rows[tier]) if r['prompt_id'] == pid), None)
                         for pid in ids} for tier, ids in gaps.items() if ids}
    if git('status', '--porcelain', '--', *SCRIPTS).strip():
        raise SystemExit('commit the scripts first: the bundle carries the committed versions')
    files = {name: git('show', f'HEAD:{name}') for name in SCRIPTS}
    data = [manifest_path, *answers.values(), Path('runs/day2-manifest.jsonl'), *args.train_results]
    if cap_run:
        data += [*base_answers.values(), args.base_judgments]
    elif args.mac_judgments.exists():
        data.append(args.mac_judgments)
    for path in data:
        if not args.development_only:
            packaged = path.read_bytes()
        elif path in args.train_results:
            packaged = jsonl_bytes(row for row in read_jsonl(path) if row['split'] == 'train')
        elif path == Path('runs/day2-manifest.jsonl'):
            packaged = jsonl_bytes(row for row in read_jsonl(path) if row['split'] in ('train', 'validation'))
        else:
            packaged = jsonl_bytes(everyday_rows(path))
        files[path.as_posix()] = packaged
    version, digests = ollama_facts(args.ollama_url)
    needed = [*TIER_MODELS.values(), args.judge_model]
    missing = [m for m in needed if m not in digests]
    if missing:
        raise SystemExit(f'Ollama on this Mac lacks {missing}; the bundle records the digests Colab must match')
    meta = {'kind': BUNDLE_KIND, 'everyday_run': cap_run or run, 'git_revision': git('rev-parse', 'HEAD').decode().strip(),
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'mac_ollama_version': version, 'model_digests': {m: digests[m] for m in needed},
            'judge_model': args.judge_model, 'tier_models': TIER_MODELS,
            'train_results': [p.as_posix() for p in args.train_results],
            'mac_judgments': args.mac_judgments.as_posix() if not cap_run and args.mac_judgments.exists() else None,
            'development_only': args.development_only,
            'answers': [p.as_posix() for p in answers.values()],
            'prompts': len(manifest), 'unanswered': unanswered, **cap_meta}
    write_zip(args.output, files, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != 'train_results'}, indent=1))
    print(f'wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)')


def results(args):
    files = {}
    for path in args.files:
        paths = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
        for p in paths:
            name = p.as_posix()
            if not safe_name(name, ('runs/', 'evidence/')):
                raise SystemExit(f'results must be under runs/ or evidence/: {name}')
            files[name] = p.read_bytes()
    meta = json.loads(args.meta.read_text()) if args.meta else {}
    meta.update(kind=RESULTS_KIND, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_zip(args.output, files, meta)
    print(f'wrote {args.output}: {len(files)} files')


def unpack(args):
    index, files = read_zip(args.zip, RESULTS_KIND, ('runs/', 'evidence/'))
    root = args.root
    for name, data in files.items():
        target = root / name
        if target.exists() and target.read_bytes() != data:
            raise SystemExit(f'refusing to overwrite a different existing file: {name}')
    written, skipped = [], []
    for name, data in files.items():
        target = root / name
        if target.exists():
            skipped.append(name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written.append(name)
    print(json.dumps({'source_revision': index.get('source_revision') or index.get('git_revision'), 'written': len(written),
                      'identical_skipped': len(skipped)}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--everyday-run', required=True)
    p.add_argument('--train-results', type=Path, nargs='+', required=True)
    p.add_argument('--mac-judgments', type=Path, default=None)
    p.add_argument('--judge-model', default='phi4:14b')
    p.add_argument('--cap-run', help='output-cap experiment run whose redone answers to pack')
    p.add_argument('--development-only', action='store_true', help='omit held-out prompts, answers, and grades')
    p.add_argument('--base-judgments', type=Path, default=None,
                   help='Colab grades of the --everyday-run answers (default runs/everyday-judgments-colab-<run>.jsonl)')
    p.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    p.add_argument('--allow-unanswered', nargs='*', default=[], metavar='PROMPT_ID',
                   help='prompts that fail every retry (recorded in the bundle; labels skip them)')
    p.add_argument('--output', type=Path, required=True)
    r = sub.add_parser('results')
    r.add_argument('--files', type=Path, nargs='+', required=True)
    r.add_argument('--meta', type=Path, help='JSON object merged into INDEX.json (environment record)')
    r.add_argument('--output', type=Path, required=True)
    u = sub.add_parser('unpack')
    u.add_argument('zip', type=Path)
    u.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args(argv)
    if args.command == 'pack':
        args.mac_judgments = args.mac_judgments or Path(f'runs/everyday-judgments-{args.everyday_run}.jsonl')
        args.base_judgments = args.base_judgments or Path(f'runs/everyday-judgments-colab-{args.everyday_run}.jsonl')
        if not args.output.resolve().is_relative_to(Path('runs').resolve()):
            parser.error('the bundle holds model answers and must be written under runs/ (git-ignored)')
    {'pack': pack, 'results': results, 'unpack': unpack}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
