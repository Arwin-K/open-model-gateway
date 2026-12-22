"""Local NVIDIA Nemotron choice routing with an optional trained CLI fallback."""
from dataclasses import replace
import time

import httpx

from ..config import Backend, Settings
from . import success_router
from .contracts import Decision, RoutingError, RoutingRequest, require_eligible

POLICY = 'nemotron-decision'
BACKEND = Backend('decision', 'nemotron-3.5-decision:8b-nvfp4', 'http://127.0.0.1:11434/v1')
TIER_DESCRIPTIONS = {
    'small': 'The cheapest local model for straightforward questions and simple instructions.',
    'medium': 'The stronger local model for harder reasoning, coding, and multistep instructions.',
    'frontier': 'The most capable and expensive model for tasks the local models are unlikely to answer correctly.',
}


class NemotronRouter:
    name = POLICY
    version = '1'
    question_version = 'nemotron-routing-choice-v1'

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    async def decide(self, request: RoutingRequest) -> Decision:
        tiers = request.eligible_tiers
        if not tiers:
            raise RoutingError('no eligible generator for Nemotron')
        identity = {'request_id': request.request_id, 'settings_fingerprint': request.settings_fingerprint}
        if len(tiers) == 1:
            return Decision(tiers[0], 'only-eligible-tier', '1', 0.0,
                            raw_value='only one eligible generation tier', **identity)

        criteria = {tier: f'{self.settings.backend(tier).model}. {TIER_DESCRIPTIONS[tier]}' for tier in tiers}
        body = {
            'model': BACKEND.model,
            'state': request.text,
            'questions': {'route': {
                'type': 'choice',
                'instructions': 'Which eligible generation model is the cheapest one likely to answer the '
                                'latest user request correctly? Use earlier messages as context.',
                'criteria': criteria,
            }},
        }
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds, trust_env=False,
                                         transport=self.transport) as client:
                response = await client.post(BACKEND.base_url + '/systemone', json=body)
                response.raise_for_status()
                data = response.json()
            answer = data['answers']['route']
            selected, probabilities = answer['choice'], answer['probabilities']
            if (data['model'] != BACKEND.model or answer['type'] != 'choice' or selected not in tiers
                    or not isinstance(probabilities, dict) or set(probabilities) != set(tiers)
                    or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities.values())
                    or abs(sum(probabilities.values()) - 1) > .02
                    or probabilities[selected] != max(probabilities.values())):
                raise ValueError('invalid Nemotron choice')
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise RoutingError(f'Ollama rejected the Nemotron decision request (HTTP {status})') from exc
        except httpx.HTTPError as exc:
            raise RoutingError(f'Ollama Nemotron decision unavailable ({type(exc).__name__})') from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise RoutingError('Ollama returned an invalid Nemotron decision') from exc

        usage = data.get('usage')
        if not isinstance(usage, dict):
            usage = {}
        usage = {k: v for k, v in usage.items()
                 if k in {'input_tokens', 'output_tokens'} and type(v) is int and v >= 0}
        return Decision(selected, self.name, self.version, (time.perf_counter() - started) * 1000,
                        probability_event='choice among eligible generation tiers', probabilities=probabilities,
                        question_version=self.question_version, decision_model=BACKEND.model, usage=usage,
                        raw_value=f'Nemotron chose {selected} (choice probability {probabilities[selected]:.3f})',
                        **identity)


class NemotronWithFallback:
    name = 'nemotron-fallback'
    version = '1'

    def __init__(self, settings: Settings):
        self.settings = settings
        self.primary = NemotronRouter(settings)
        self._fallback = None

    def prepare_fallback(self):
        if self._fallback is None:
            self._fallback = success_router.build(self.settings)
        return self._fallback

    async def decide(self, request: RoutingRequest) -> Decision:
        if not request.eligible_tiers:
            raise RoutingError('no eligible generator for this request')
        started = time.perf_counter()
        try:
            decision = require_eligible(await self.primary.decide(request), request)
            cutoff = self.settings.nemotron_min_probability
            if decision.probabilities and decision.probabilities[decision.tier] < cutoff:
                raise RoutingError(f'Nemotron choice probability below {cutoff:g}')
            return decision
        except RoutingError as exc:
            reason = str(exc)

        try:
            fallback = require_eligible(await self.prepare_fallback().decide(request), request)
        except (RoutingError, success_router.RouterArtifactError, ValueError) as exc:
            raise RoutingError(f'{reason}. DistilBERT fallback unavailable: {exc}') from exc
        return replace(fallback, outcome='fallback_selected', fallback_reason=reason,
                       duration_ms=(time.perf_counter() - started) * 1000)
