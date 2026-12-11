"""Bounded local Ollama HTTP calls and measured routing context checks."""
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
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._model_checked = False
        self.last_budget: dict[str, int] = {}

    def _request(self, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.settings.ollama_host + path, data=body,
                                         headers={'Content-Type': 'application/json'})
        for attempt in range(self.settings.max_retries + 1):
            try:
                with self.opener.open(request, timeout=self.settings.router_timeout_seconds) as response:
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
        if self.settings.router_model not in names:
            raise LLMError('model_unavailable', 'Configured router model is not installed; no download attempted')
        self._model_checked = True

    def measure_context(self, prompt: str, schema: dict) -> dict[str, int]:
        self.ensure_model()
        probe = self._request('/api/chat', self._payload(prompt, schema, ROUTER_PROBE_CONTEXT, 1))
        count = probe.get('prompt_eval_count')
        if type(count) is not int or count < 1:
            raise LLMError('context_measurement_failed', 'Ollama did not report routing prompt token usage')
        required = count + self.settings.router_num_predict + 128
        self.last_budget = {'prompt_tokens': count, 'reserved_output_tokens': self.settings.router_num_predict,
                            'safety_tokens': 128, 'required_tokens': required,
                            'configured_tokens': self.settings.router_num_ctx}
        # Single-message prompts cannot silently drop a whole schema message. A probe
        # at/near its 8192-token ceiling is rejected as potentially truncated.
        if required > ROUTER_PROBE_CONTEXT or required > self.settings.router_num_ctx:
            raise LLMError('routing_context_too_small',
                           f'Routing requires at least {required} context tokens; configured {self.settings.router_num_ctx}')
        return dict(self.last_budget)

    def _payload(self, prompt: str, schema: dict, context: int, output: int) -> dict:
        return {'model': self.settings.router_model, 'messages': [{'role': 'user', 'content': prompt}],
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
