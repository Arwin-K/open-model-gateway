import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from laya_gateway.chat import complete_local
from laya_gateway.config import ConfigError, from_env
from laya_gateway.routing import nemotron, success_router
from laya_gateway.routing.admission import request_for
from laya_gateway.routing.contracts import RoutingError
from laya_gateway.transport import BackendTransport
from laya_gateway.ui.session import ChatSession


def choice(*, selected='small', probabilities=None):
    return {'model': nemotron.BACKEND.model, 'answers': {'route': {
        'type': 'choice', 'choice': selected,
        'probabilities': probabilities if probabilities is not None else {'small': .8, 'medium': .2},
    }}, 'usage': {'input_tokens': 42, 'output_tokens': 1}}


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.delenv('LAYA_GATEWAY_FRONTIER_API_KEY', raising=False)
    monkeypatch.setenv('LAYA_GATEWAY_ROUTER_POLICY', nemotron.POLICY)
    monkeypatch.setenv('LAYA_GATEWAY_WEB', 'off')
    return from_env()


def build_primary(monkeypatch, handler):
    router_class = nemotron.NemotronRouter
    monkeypatch.setattr(nemotron, 'NemotronRouter', lambda settings: router_class(
        settings, transport=httpx.MockTransport(handler)))


def request_for_hello(settings):
    return request_for(settings, ({'role': 'user', 'content': 'Hello'},), 16, 'request-1')


def test_auto_chat_routes_through_nemotron_then_generates(settings, monkeypatch):
    seen = []

    def decide(request):
        seen.append(request.url.path)
        assert str(request.url) == 'http://127.0.0.1:11434/v1/systemone'
        assert 'Authorization' not in request.headers
        body = json.loads(request.content)
        assert body['model'] == nemotron.BACKEND.model
        assert body['state'] == 'user: Hello'
        assert set(body['questions']['route']['criteria']) == {'small', 'medium'}
        return httpx.Response(200, json=choice())

    def generate(request):
        seen.append(request.url.path)
        assert json.loads(request.content)['model'] == settings.small.model
        return httpx.Response(200, json={'choices': [{'message': {'content': 'Hi!'}}]})

    build_primary(monkeypatch, decide)

    async def run():
        transport = BackendTransport(5, transport=httpx.MockTransport(generate))
        try:
            return await complete_local(settings, 'Hello', transport=transport, web=False)
        finally:
            await transport.close()

    result = asyncio.run(run())
    assert seen == ['/v1/systemone', '/v1/chat/completions']
    assert result.answer == 'Hi!' and result.decision.policy == nemotron.POLICY
    assert result.decision.probability_event == 'choice among eligible generation tiers'
    assert result.decision.usage == {'input_tokens': 42, 'output_tokens': 1}


@pytest.mark.parametrize('status,response,cutoff,reason', [
    (404, {}, 0, 'HTTP 404'),
    (200, choice(selected='frontier'), 0, 'invalid Nemotron decision'),
    (200, choice(probabilities={'small': .6, 'medium': .4}), .75, 'choice probability below 0.75'),
])
def test_failed_primary_uses_the_existing_success_cascade(settings, monkeypatch, status, response, cutoff, reason):
    settings = replace(settings, nemotron_min_probability=cutoff)
    build_primary(monkeypatch, lambda request: httpx.Response(status, json=response))
    manifest = success_router.RouterManifest(
        path=None, raw={'base_model': 'distilbert'}, tiers=('small', 'medium'),
        backend_models={'small': settings.small.model, 'medium': settings.medium.model},
        max_length=32, temperatures={'small': 1., 'medium': 1.},
        thresholds={'0.90': {'small': .9, 'medium': .7}}, run_id='fixture',
    )

    class Scorer:
        def score(self, text):
            assert text == 'Hello'
            return {'small': .2, 'medium': .8}

    fallback = success_router.SuccessCascadeRouter(manifest, Scorer(), target='0.90',
                                                  configured_models=manifest.backend_models)
    monkeypatch.setattr(success_router, 'build', lambda s: fallback)
    request = request_for_hello(settings)
    decision = asyncio.run(nemotron.NemotronWithFallback(settings).decide(request))
    assert decision.tier == 'medium' and decision.policy == 'success-cascade'
    assert decision.outcome == 'fallback_selected' and reason in decision.fallback_reason
    assert decision.request_id == request.request_id and not decision.would_escalate


def test_unavailable_primary_and_missing_artifact_fail_routing(settings, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError('refused', request=request)

    build_primary(monkeypatch, refuse)
    settings = replace(settings, router_artifact='')
    with pytest.raises(RoutingError, match='ConnectError.*DistilBERT fallback unavailable'):
        asyncio.run(nemotron.NemotronWithFallback(settings).decide(request_for_hello(settings)))


def test_only_eligible_tier_skips_model_call(settings):
    def unexpected(request):
        pytest.fail('One eligible tier requires no HTTP request')

    router = nemotron.NemotronRouter(settings, transport=httpx.MockTransport(unexpected))
    request = replace(request_for_hello(settings), eligible_tiers=('medium',))
    decision = asyncio.run(router.decide(request))
    assert decision.policy == 'only-eligible-tier' and decision.tier == 'medium'
    assert decision.decision_model is None and not decision.probabilities


def test_terminal_session_can_use_nemotron_without_loading_a_fallback(settings, monkeypatch):
    build_primary(monkeypatch, lambda request: httpx.Response(200, json=choice()))
    settings = replace(settings, router_artifact='')

    async def run():
        session = ChatSession(settings)
        try:
            await session.warm_up()
            session.messages.append({'role': 'user', 'content': 'Hello'})
            return await session._route(16)
        finally:
            await session.close()

    tier, decision, sticky = asyncio.run(run())
    assert tier == 'small' and decision.policy == nemotron.POLICY and sticky is None


def test_choice_probability_cutoff_validated(monkeypatch):
    monkeypatch.setenv('LAYA_GATEWAY_NEMOTRON_MIN_PROBABILITY', 'nan')
    with pytest.raises(ConfigError, match='NEMOTRON_MIN_PROBABILITY'):
        from_env()
