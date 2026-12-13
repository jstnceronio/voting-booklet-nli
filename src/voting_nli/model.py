from collections.abc import Callable
from time import perf_counter

from openai import APITimeoutError, OpenAI

from voting_nli.config import Settings


REQUEST_TIMEOUT_SECONDS = 180
MAX_REQUEST_RETRIES = 2
CLAIM_CHECK_TIMEOUT_SECONDS = 90
CLAIM_REQUEST_TIMEOUT_SECONDS = 60
SCOPED_RAG_CHECK_TIMEOUT_SECONDS = 180
SCOPED_RAG_REQUEST_TIMEOUT_SECONDS = 120


def claim_timeout_limits(*, evidence_rag: bool) -> tuple[int, int]:
    """Return the browser job budget and the maximum duration of one model request."""
    if evidence_rag:
        return SCOPED_RAG_CHECK_TIMEOUT_SECONDS, SCOPED_RAG_REQUEST_TIMEOUT_SECONDS
    return CLAIM_CHECK_TIMEOUT_SECONDS, CLAIM_REQUEST_TIMEOUT_SECONDS


def claim_deadline(started: float, budget: float = CLAIM_CHECK_TIMEOUT_SECONDS) -> float:
    """Leave time to publish the result before the browser watchdog expires."""
    return started + budget - min(3, budget / 10)


class ModelTimeoutError(TimeoutError):
    def __init__(self, stage: str, cause: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.cause = cause


class Model:
    def __init__(
        self, *, timeout_seconds: float = REQUEST_TIMEOUT_SECONDS, max_retries: int = MAX_REQUEST_RETRIES,
        deadline: float | None = None, on_stage: Callable[[str], None] | None = None,
    ):
        self.settings = Settings()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.deadline = deadline
        self.on_stage = on_stage
        self.client = OpenAI(
            api_key=self.settings.api_key, base_url=self.settings.base_url,
            timeout=timeout_seconds, max_retries=max_retries,
        )

    def get_response(self, message: str, *, stage: str = "model") -> tuple[str | None, dict]:
        started = perf_counter()
        if self.on_stage is not None:
            self.on_stage(stage)
        timeout = self.timeout_seconds
        request_options = {}
        if self.deadline is not None:
            timeout = min(timeout, self.deadline - perf_counter())
            if timeout <= 0:
                raise ModelTimeoutError(stage, "deadline", f"Time limit reached before the {stage} request.")
            request_options["timeout"] = timeout
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=[
                    {"role": "user", "content": message},
                ],
                **request_options,
            )
        except APITimeoutError as error:
            cause = type(error.__cause__).__name__ if error.__cause__ is not None else type(error).__name__
            raise ModelTimeoutError(
                stage, cause, f"{stage} request timed out after {self.max_retries + 1} attempt(s) "
                f"({timeout:g}s timeout per attempt; cause={cause})."
            ) from error
        elapsed_ms = (perf_counter() - started) * 1000
        usage = response.usage
        metrics = {
            "input_tokens": usage.prompt_tokens if usage is not None else None,
            "output_tokens": usage.completion_tokens if usage is not None else None,
            "inference_time_ms": round(elapsed_ms, 3),
        }
        content = response.choices[0].message.content
        # Apertus can include reasoning before its final-answer marker.
        if content and "<|inner_suffix|>" in content:
            content = content.rsplit("<|inner_suffix|>", 1)[1].strip()
        return content, metrics

