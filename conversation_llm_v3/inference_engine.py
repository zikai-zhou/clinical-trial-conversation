import os
import time
from typing import List, Optional

# import dspy
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage, AssistantMessage
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ServiceResponseError, HttpResponseError, AzureError


TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}

class AzureInferenceEngine:
    def __init__(
        self,
        endpoint: str,
        api_key_env_var: str = "AZURE_OPENAI_API_KEY",
        model_name: str = "gpt-4o",
        default_temperature: float = 0.0,
        default_max_tokens: int = 8192 * 2,
        # timeout/retry defaults
        per_attempt_read_timeout: float = 55.0,  # seconds (must be <= any server limits)
        per_attempt_connect_timeout: float = 10.0,
        max_retries: int = 3,
        base_backoff: float = 1.0,   # seconds
        backoff_jitter: float = 0.25 # seconds
    ):
        api_key = os.environ.get(api_key_env_var)
        if not api_key:
            raise ValueError(f"Env var '{api_key_env_var}' not set or empty.")

        self.client = ChatCompletionsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
            # You may also pass default sampling params here if you want them client-wide.
        )

        self.model_name = model_name
        self.kwargs = {
            "temperature": default_temperature,
            "max_tokens": default_max_tokens
        }

        self._read_timeout = per_attempt_read_timeout
        self._conn_timeout = per_attempt_connect_timeout
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._backoff_jitter = backoff_jitter

    def _sleep_backoff(self, attempt: int, retry_after: Optional[float] = None):
        if retry_after is not None:
            time.sleep(retry_after)
            return
        # exponential backoff with tiny jitter
        delay = (2 ** (attempt - 1)) * self._base_backoff + (self._backoff_jitter * (0.5 - time.time() % 1))
        time.sleep(max(0.0, delay))

    def run(self, messages: List, temperature: Optional[float] = None, max_tokens: Optional[int] = None, **kwargs):
        if temperature is None:
            temperature = self.kwargs["temperature"]
        if max_tokens is None:
            max_tokens = self.kwargs["max_tokens"]

        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                # Per-attempt transport timeouts:
                response = self.client.complete(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    model=self.model_name,
                    top_p=0.001,
                    seed=42,
                    # Transport-level timeouts (connection + read):
                    connection_timeout=self._conn_timeout,
                    read_timeout=self._read_timeout,
                    **kwargs
                )
                return response.choices[0].message.content

            except ServiceResponseError as e:
                # Network/timeout errors (e.g., read timeout). Safe to retry.
                last_error = e
                if attempt < self._max_retries:
                    self._sleep_backoff(attempt)
                    continue
                raise

            except HttpResponseError as e:
                last_error = e
                status = getattr(e, "status_code", None)
                if status in TRANSIENT_STATUS and attempt < self._max_retries:
                    # Honor Retry-After header if present (seconds)
                    retry_after = None
                    try:
                        h = (e.response.headers or {})
                        if "retry-after" in h:
                            retry_after = float(h["retry-after"])
                    except Exception:
                        pass
                    self._sleep_backoff(attempt, retry_after=retry_after)
                    continue
                raise

            except AzureError as e:
                # Other SDK errors; retry once if early attempts, otherwise bubble up
                last_error = e
                if attempt < self._max_retries:
                    self._sleep_backoff(attempt)
                    continue
                raise

        # Should not reach here; surface the last error just in case
        if last_error:
            raise last_error

    def __call__(self, prompt: str, **kwargs):
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            UserMessage(content=prompt)
        ]
        content = self.run(messages, **kwargs)
        return [content]
