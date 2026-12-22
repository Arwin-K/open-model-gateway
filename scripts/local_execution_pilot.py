"""Exercise the local cascade and semantic-cache components on 12 development cases."""
import argparse
import asyncio
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from laya_gateway.cache.benchmark_data import load
from laya_gateway.cache.check import LayaCacheChecker
from laya_gateway.cache.embedding import MODEL, MiniLMEncoder
from laya_gateway.cache.evaluation import CacheObservation, report
from laya_gateway.cache.index import FaissAnswerIndex
from laya_gateway.cache.retrieval import CacheRetriever
from laya_gateway.cache.scope import CacheEntry, make_scope
from laya_gateway.config import from_env
from laya_gateway.day6.common import digest, write_new
from laya_gateway.execution.acceptance import AcceptancePolicy
from laya_gateway.execution.cascade import CascadeEngine, ExecutionRequest
from laya_gateway.execution.verifier import LayaAnswerVerifier
from laya_gateway.routing.laya_runtime import LayaRuntime
from laya_gateway.transport import BackendTransport

TIERS = ('small', 'medium')
OUTPUT_TOKENS = 32
SIMILARITY = .75
VERIFICATION = .5
SCOPE = 'local-execution-development-pilot-v1'


def messages(question):
    return ({'role': 'system', 'content': 'Respond only with the short answer.'},
            {'role': 'user', 'content': question})


class LocalGenerator:
    def __init__(self, settings, transport):
        self.settings = settings
        self.transport = transport

    async def generate(self, tier, messages, max_output_tokens, temperature, deadline_seconds):
        backend = self.settings.backend(tier)
        return await asyncio.wait_for(self.transport.complete(backend, {
            'model': backend.model, 'messages': messages, 'max_tokens': max_output_tokens,
            'temperature': temperature, 'stream': False,
        }), timeout=deadline_seconds)


async def run(cases, index_dir, revision):
    settings = from_env()
    if any(settings.backend(t).base_url != 'http://127.0.0.1:11434/v1' for t in TIERS):
        raise ValueError('this pilot requires the loopback Ollama generation backends')
    models = {tier: settings.backend(tier).model for tier in TIERS}
    identity = f'{MODEL}@{revision}'
    encoder = MiniLMEncoder(revision=revision)
    verifier = LayaRuntime(settings)
    transport = BackendTransport(settings.timeout_seconds)
    generator = LocalGenerator(settings, transport)
    cache_rows, cache_details, cascades = [], [], []
    try:
        await verifier.initialize()
        cascade = CascadeEngine(generator, LayaAnswerVerifier(verifier),
                                AcceptancePolicy(VERIFICATION, SCOPE), models)
        checker = LayaCacheChecker(verifier, threshold=VERIFICATION, threshold_source=SCOPE)
        now = datetime.now(timezone.utc)
        with FaissAnswerIndex(index_dir, dimension=encoder.dimension, embedding_identity=identity) as index:
            retriever = CacheRetriever(index, encoder, threshold=SIMILARITY, threshold_source=SCOPE)

            def scope_for(history):
                return make_scope(history, namespace=SCOPE, embedding_identity=identity,
                                  policy_identity=SCOPE, model_identity=models['small'],
                                  max_output_tokens=OUTPUT_TOKENS, temperature=0)

            seeds = {case.group_id: case for case in cases}
            entries, vectors = [], []
            for ident, case in seeds.items():
                scope = scope_for(messages(case.seed_question))
                entry = CacheEntry(ident, scope.fingerprint, case.seed_question, case.seed_answer,
                                   now.isoformat(), (now + timedelta(hours=1)).isoformat(),
                                   'small', 'hand-authored-reference', 'accepted', True, identity)
                entries.append(asdict(entry))
                vectors.append((await encoder.encode(case.seed_question)).vector)
            index.save(entries, vectors)

            for mode in ('disabled', 'similarity_only', 'verified'):
                for order, case in enumerate(cases):
                    started = time.perf_counter()
                    history = messages(case.query)
                    scope = scope_for(history)
                    matches = await retriever.lookup(case.query, scope) if mode != 'disabled' else []
                    candidate = matches[0] if matches else None
                    check = await checker.check(candidate, history, scope) if candidate and mode == 'verified' else None
                    reuse = bool(candidate and (mode == 'similarity_only' or check.outcome == 'accepted'))
                    usage = []
                    if check:
                        usage.append(check.usage.get('input_tokens'))
                    if reuse:
                        answer = candidate.entry.answer
                    else:
                        response = await generator.generate('small', history, OUTPUT_TOKENS, 0, 60)
                        answer = response['choices'][0]['message']['content']
                        usage.append(response.get('usage', {}).get('total_tokens'))
                    status = ('error' if check.outcome == 'miss' else check.outcome) if check else None
                    cache_rows.append(CacheObservation(case.case_id, mode, 'real', SCOPE, 'cache-v1', identity,
                                                      order, False, bool(matches), reuse, status,
                                                      mode != 'disabled' and not reuse, answer,
                                                      (time.perf_counter() - started) * 1000, (None,), tuple(usage)))
                    cache_details.append({'case_id':case.case_id, 'relation':case.relation, 'mode':mode,
                                          'cosine':candidate.cosine_similarity if candidate else None,
                                          'check':asdict(check) if check else None})

            for case in cases:
                request = ExecutionRequest(case.case_id, messages(case.query), OUTPUT_TOKENS, 0, TIERS,
                                           time.monotonic() + 90)
                outcome = await cascade.run(request)
                rows = [asdict(attempt) for attempt in outcome.attempts]
                for row in rows:
                    row.pop('response')
                answer = next((a.answer for a in outcome.attempts if a.tier == outcome.accepted_tier), None)
                cascades.append({'case_id':case.case_id, 'status':outcome.status, 'tier':outcome.accepted_tier,
                                 'matches_reference':bool(answer and answer.strip().casefold() ==
                                                          case.query_answer.strip().casefold()), 'attempts':rows})
    finally:
        verifier.close()
        await transport.close()
    return {'source':SCOPE, 'execution':'real', 'embedding':identity, 'generators':models,
            'similarity_threshold':SIMILARITY, 'verification_threshold':VERIFICATION,
            'threshold_status':'pilot values, no deployment threshold selected',
            'seed_origin':'hand-authored reference pairs', 'cache':report(cases, cache_rows),
            'cache_observations':[asdict(row) for row in cache_rows], 'cache_details':cache_details,
            'cascade_observations':cascades}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--embedding-revision', required=True)
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        parser.error('use a single run directory name')
    case_path = Path('data/cache_benchmark_v1.jsonl')
    run_dir = Path('runs') / args.run_id
    run_dir.mkdir()
    summary = asyncio.run(run(load(case_path), run_dir / 'index', args.embedding_revision))
    summary.update(run_id=args.run_id, cases_sha256=digest(case_path))
    write_new(run_dir / 'observations.json', summary)
    print(run_dir / 'observations.json')


if __name__ == '__main__':
    main()
