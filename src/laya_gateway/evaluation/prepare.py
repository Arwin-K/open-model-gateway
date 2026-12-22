"""Build the frozen evaluation manifest from pinned source snapshots."""
import json
from pathlib import Path

from .datasets import GSM_REV, MMLU_REV, fetch_mbpp, fetch_parquet, read_jsonl
from .manifest import build, load_all, same_assignment, save

EXPECTED_ROWS = {'gsm8k-train.jsonl': 7473, 'mmlu-test.jsonl': 14042, 'mbpp-sanitized.jsonl': 427}


def prepare(*, offline=False, previous=None):
    sources = Path('data/day2_sources')
    if offline:
        for name, expected in EXPECTED_ROWS.items():
            found = sum(1 for _ in read_jsonl(sources / name))
            if found != expected:
                raise ValueError(f'{name}: {found} rows, expected {expected}. Re-fetch the pinned snapshots.')
            print(name, found, flush=True)
    else:
        print('gsm8k', fetch_parquet('openai/gsm8k', GSM_REV, 'main/train-00000-of-00001.parquet',
                                   sources / 'gsm8k-train.jsonl'), flush=True)
        print('mmlu', fetch_parquet('cais/mmlu', MMLU_REV, 'all/test-00000-of-00001.parquet',
                                  sources / 'mmlu-test.jsonl'), flush=True)
        print('mbpp', fetch_mbpp(sources / 'mbpp-sanitized.jsonl'), flush=True)
    prompts = build(sources)
    if previous:
        same_assignment(load_all(Path(previous)), prompts)
        print('split assignment unchanged from', previous, flush=True)
    save(prompts, Path('runs/day2-manifest.jsonl'))
    index = ({'prompt_id': p.prompt_id, 'task': p.task, 'split': p.split, 'group_id': p.group_id,
              'dataset_revision': p.dataset_revision, 'template_fingerprint': p.template_fingerprint}
             for p in prompts)
    index_path = Path('docs/day2-manifest-index.jsonl')
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in index))
    print('manifest', len(prompts), flush=True)
