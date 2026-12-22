"""Run the explicitly frozen local held-out comparison once, with private checkpoints."""
import argparse
import asyncio
import fcntl
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import httpx

from laya_gateway.config import from_env
from laya_gateway.day6.common import digest, read_json, write_new
from laya_gateway.day6.freeze import audit
from laya_gateway.day6.uncertainty import paired_difference
from laya_gateway.evaluation.manifest import load
from laya_gateway.evaluation.records import Result
from laya_gateway.evaluation.runner import RunBudget, RunLimits, _evaluate_one, settings_fingerprint
from laya_gateway.routing.admission import request_for
from laya_gateway.routing.contracts import RoutingError, require_eligible
from laya_gateway.routing.nemotron import BACKEND as NEMOTRON_BACKEND, NemotronWithFallback
from laya_gateway.transport import BackendTransport

LOCAL = ('small', 'medium')
ENDPOINT = 'http://127.0.0.1:11434'


def verify_freeze(args):
    supplied = read_json(args.audit)
    if digest(args.audit) != args.approve_audit_sha256 or not supplied.get('ready_for_test'):
        raise PermissionError('the passing freeze report must be explicitly approved by its SHA-256')
    if supplied.get('profile') != 'local' or supplied != audit(args.manifest, args.development, args.freeze):
        raise PermissionError('the approved freeze no longer matches the local inputs')
    frozen = read_json(args.freeze)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if frozen['source_revision'] != revision:
        raise PermissionError('check out the frozen source revision before using the held-out test')
    return frozen


async def check_runtime(frozen, settings):
    for tier in LOCAL:
        if settings.backend(tier).base_url != ENDPOINT + '/v1':
            raise ValueError('frozen test requires both local Ollama generation backends')
    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
        version = await client.get(ENDPOINT + '/api/version')
        tags = await client.get(ENDPOINT + '/api/tags')
        version.raise_for_status()
        tags.raise_for_status()
    installed = {row['name']: row['digest'] for row in tags.json()['models']}
    models = {tier: settings.backend(tier).model for tier in LOCAL} | {'nemotron': NEMOTRON_BACKEND.model}
    if (not all(installed.get(model) for model in models.values()) or
            version.json()['version'] != frozen['runtime']['ollama_version'] or
            {key: installed.get(model) for key, model in models.items()} != frozen['runtime']['model_digests']):
        raise ValueError('installed Ollama version or model digests differ from the freeze')
    artifact = Path(settings.router_artifact)
    for name, expected in frozen['runtime']['distilbert_files'].items():
        if digest(artifact / name) != expected:
            raise ValueError('trained DistilBERT artifact differs from the freeze')


def saved(path, key):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        identity = key(row)
        if identity in rows:
            raise ValueError('duplicate held-out checkpoint')
        rows[identity] = row
    return rows


def append(stream, row):
    stream.write(json.dumps(row, sort_keys=True) + '\n')
    stream.flush()


async def measure(prompts, settings, limits, folder, run_id):
    route_file = folder / 'decisions.jsonl'
    results_file = folder / 'generation.jsonl'
    routes = saved(route_file, lambda row: row['prompt_id'])
    results = saved(results_file, lambda row: (row['prompt_id'], row['tier']))
    router = NemotronWithFallback(settings)
    distilbert = router.prepare_fallback()
    if len(routes) < len(prompts):
        with route_file.open('a') as stream:
            for prompt in prompts:
                if prompt.prompt_id in routes:
                    continue
                request = request_for(settings, ({'role':'user','content':prompt.prompt},),
                                      limits.output_tokens, prompt.prompt_id)
                row = {'prompt_id':prompt.prompt_id}
                for policy, impl in (('nemotron', router), ('distilbert', distilbert)):
                    try:
                        decision = require_eligible(await impl.decide(request), request)
                        row[policy] = {'tier':decision.tier, 'policy':decision.policy,
                                       'outcome':decision.outcome, 'duration_ms':decision.duration_ms}
                    except RoutingError as exc:
                        row[policy] = {'tier':None, 'error':str(exc)}
                append(stream, row)
                routes[prompt.prompt_id] = row
                if len(routes) % 25 == 0:
                    print(f'decisions {len(routes)}/{len(prompts)}', flush=True)
    budget = RunBudget(limits)
    transport = BackendTransport(settings.timeout_seconds)
    try:
        with results_file.open('a') as stream:
            for tier in LOCAL:
                for prompt in prompts:
                    key = (prompt.prompt_id, tier)
                    route = routes[prompt.prompt_id]
                    if key in results or (tier == 'small' and all(
                            route[policy]['tier'] != 'small' for policy in ('nemotron', 'distilbert'))):
                        continue
                    result = await _evaluate_one(prompt, tier, run_id, settings, transport, budget, limits)
                    if result.error_category == 'run_budget_exhausted':
                        raise RuntimeError('frozen test generation budget exhausted')
                    row = result.model_dump(mode='json')
                    append(stream, row)
                    results[key] = row
                    if len(results) % 25 == 0:
                        print(f'generated {len(results)} results', flush=True)
    finally:
        await transport.close()

    results = {key: Result.model_validate(row) for key, row in results.items()}
    policies = {}
    for policy in ('always-medium', 'nemotron', 'distilbert'):
        scores = {}
        tier_counts = dict.fromkeys(LOCAL, 0)
        fallbacks = 0
        for prompt in prompts:
            ident = prompt.prompt_id
            decision = {'tier':'medium'} if policy == 'always-medium' else routes[ident][policy]
            tier = decision['tier']
            if tier:
                tier_counts[tier] += 1
            result = results.get((ident, tier))
            scores[ident] = int(bool(result and result.outcome == 'correct'))
            fallbacks += decision.get('outcome') == 'fallback_selected'
        policies[policy] = {'prompts':len(scores), 'correct':sum(scores.values()),
                            'tier_counts':tier_counts, 'fallback_selections':fallbacks, 'scores':scores}
    medium = policies['always-medium']['scores']
    groups = {p.prompt_id:p.group_id for p in prompts}
    for policy in policies.values():
        policy['versus_always_medium'] = paired_difference(medium, policy.pop('scores'), groups=groups)
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--development', type=Path, action='append', required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--approve-audit-sha256', required=True)
    args = parser.parse_args()
    frozen = verify_freeze(args)
    settings = replace(from_env(), frontier_max_requests=0, frontier_max_tokens=0, frontier_max_usd=0,
                       router_target=frozen['thresholds']['distilbert_target'],
                       nemotron_min_probability=frozen['thresholds']['nemotron_min_probability'])
    protocol = frozen['test_protocol']
    limits = RunLimits(protocol['max_requests'], protocol['max_tokens'], 0,
                       output_tokens=protocol['output_tokens'], temperature=protocol['temperature'])
    if any(row['fingerprint'] != settings_fingerprint(limits) for row in frozen['generation_settings'].values()):
        raise ValueError('held-out generation settings differ from the development freeze')
    asyncio.run(check_runtime(frozen, settings))
    run_id = 'heldout-local-' + digest(args.audit)[:16]
    folder = Path('runs') / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = folder / 'report.json'
        if output.exists():
            raise FileExistsError('this frozen held-out evaluation has already completed')
        prompts = load(args.manifest, 'test', allow_test=True)
        policies = asyncio.run(measure(prompts, settings, limits, folder, run_id))
        write_new(output, {'run_id':run_id, 'audit_sha256':digest(args.audit), 'policies':policies,
                           'decision_sha256':digest(folder / 'decisions.jsonl'),
                           'generation_sha256':digest(folder / 'generation.jsonl')})
    print(output)


if __name__ == '__main__':
    main()
