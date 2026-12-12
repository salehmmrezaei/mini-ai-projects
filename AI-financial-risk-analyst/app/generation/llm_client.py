"""Bounded local Ollama calls with measured routing and generation contexts."""
from __future__ import annotations
import json
import logging
import time
import urllib.error
import urllib.request
from app.config import Settings, ROUTER_PROBE_CONTEXT

logger = logging.getLogger(__name__)

class LLMError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)

class OllamaClient:
    def __init__(self, settings: Settings | None = None, *, role: str = "router") -> None:
        self.settings = settings or Settings.from_env()
        if role not in {'router', 'generator'}:
            raise ValueError('Unknown local inference role')
        self.role = role
        self.model = self.settings.router_model if role == 'router' else self.settings.generator_model
        self.context_limit = self.settings.router_num_ctx if role == 'router' else self.settings.num_ctx
        self.output_limit = self.settings.router_num_predict if role == 'router' else self.settings.num_predict
        self.timeout = self.settings.router_timeout_seconds if role == 'router' else self.settings.generator_timeout_seconds
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._model_checked = False
        self.last_budget: dict[str, int] = {}

    def _request(self, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.settings.ollama_host + path, data=body,
                                         headers={'Content-Type': 'application/json'})
        for attempt in range(self.settings.max_retries + 1):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    content = response.read(1_000_001)
                if len(content) > 1_000_000:
                    raise LLMError('invalid_llm_response', 'Local model response exceeded the size bound')
                result = json.loads(content)
                if not isinstance(result, dict):
                    raise LLMError('invalid_llm_response', 'Local model returned a non-object response')
                return result
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == self.settings.max_retries:
                    raise LLMError('llm_request_failed', 'Local Ollama rejected the request') from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt == self.settings.max_retries:
                    raise LLMError('llm_unavailable', 'Local Ollama is unavailable or timed out') from error
            except (ValueError, UnicodeError) as error:
                raise LLMError('invalid_llm_response', 'Local Ollama returned invalid JSON') from error
        raise LLMError('llm_unavailable', 'Local Ollama request failed')

    def ensure_model(self) -> None:
        if self._model_checked:
            return
        names = {item.get('name', item.get('model')) for item in self._request('/api/tags').get('models', [])}
        if self.model not in names:
            raise LLMError('model_unavailable', 'Configured local model is not installed; no download attempted')
        self._model_checked = True

    def measure_context(self, prompt: str, schema: dict, *, enforce: bool = True) -> dict[str, int]:
        self.ensure_model()
        probe = self._request('/api/chat', self._payload(prompt, schema, ROUTER_PROBE_CONTEXT, 1))
        count = probe.get('prompt_eval_count')
        if type(count) is not int or count < 1:
            raise LLMError('context_measurement_failed', 'Ollama did not report prompt token usage')
        required = count + self.output_limit + 128
        self.last_budget = {'prompt_tokens': count, 'reserved_output_tokens': self.output_limit,
                            'safety_tokens': 128, 'required_tokens': required,
                            'configured_tokens': self.context_limit}
        # Single-message prompts cannot silently drop a whole schema message. A probe
        # at/near its 8192-token ceiling is rejected as potentially truncated.
        if required > ROUTER_PROBE_CONTEXT or (enforce and required > self.context_limit):
            raise LLMError(('routing' if self.role == 'router' else 'generator') + '_context_too_small',
                           f'{self.role.capitalize()} requires at least {required} context tokens; configured {self.context_limit}')
        return dict(self.last_budget)

    def _payload(self, prompt: str, schema: dict, context: int, output: int) -> dict:
        return {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}],
                'format': schema, 'stream': False, 'think': self.settings.think,
                'options': {'num_ctx': context, 'num_predict': output, 'temperature': self.settings.temperature}}

    def plan_json(self, prompt: str, schema: dict) -> str:
        started = time.perf_counter()
        budget = self.measure_context(prompt, schema)
        response = self._request('/api/chat', self._payload(prompt, schema, self.settings.router_num_ctx,
                                                          self.settings.router_num_predict))
        if response.get('prompt_eval_count') != budget['prompt_tokens']:
            raise LLMError('context_measurement_failed', 'Routing token counts changed; refusing a potentially truncated prompt')
        if response.get('done_reason') != 'stop' or response.get('message', {}).get('thinking'):
            raise LLMError('incomplete_llm_response', 'Routing did not complete with thinking disabled')
        content = response.get('message', {}).get('content')
        if not isinstance(content, str):
            raise LLMError('invalid_llm_response', 'Local model omitted its structured plan')
        logger.info('routing_completed', extra={'event': 'routing_completed', 'prompt_tokens': budget['prompt_tokens'],
                                              'duration_seconds': time.perf_counter() - started})
        return content

    def generate_json(self, prompt: str, schema: dict, budget: dict[str, int]) -> str:
        """Use a previously measured, bounded context without silently truncating it."""
        if budget['required_tokens'] > self.context_limit:
            raise LLMError('generator_context_too_small', 'Measured generation context exceeds configuration')
        response = self._request('/api/chat', self._payload(prompt, schema, self.context_limit, self.output_limit))
        if response.get('prompt_eval_count') != budget['prompt_tokens']:
            raise LLMError('context_measurement_failed', 'Generation input token count changed')
        if response.get('done_reason') != 'stop' or response.get('message', {}).get('thinking'):
            raise LLMError('incomplete_llm_response', 'Grounded generation did not finish normally')
        content = response.get('message', {}).get('content')
        if not isinstance(content, str):
            raise LLMError('invalid_llm_response', 'Generator omitted its structured response')
        return content
