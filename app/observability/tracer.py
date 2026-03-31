"""
Langfuse tracer
---------------
Provides a context manager that wraps one RAG request in a Langfuse trace,
with child spans for each pipeline stage.

If Langfuse keys are not configured, all calls are no-ops so the
pipeline still works without tracing.

Setup Langfuse locally (one-time):
    git clone https://github.com/langfuse/langfuse.git
    cd langfuse && docker compose up -d
    # Open http://localhost:3000, create account, copy keys to .env
"""
from __future__ import annotations

import contextlib
import time
from typing import Generator

from loguru import logger

from app.config import settings


def _get_langfuse():
    """Lazily initialise Langfuse client — returns None if not configured."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    try:
        from langfuse import Langfuse
        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as e:
        logger.warning(f"Langfuse init failed (tracing disabled): {e}")
        return None


class _NoopSpan:
    """Fallback when Langfuse is not configured — all methods are no-ops."""
    def update(self, **_): pass
    def end(self, **_): pass
    def score(self, **_): pass


class RAGTrace:
    """
    Context manager for one RAG request trace.

    Usage:
        with RAGTrace(query="What is RRF?") as trace:
            with trace.span("retrieval"):
                docs = retriever.get_relevant_documents(query)
            with trace.span("reranking"):
                reranked = rerank(query, docs)
            with trace.span("generation"):
                result = generate_answer(query, reranked)
            trace.log_generation(result, input_tokens=100, output_tokens=50, cost=0.0001)
            trace.log_quality_score(4.0, "Good answer with correct citations")
    """

    def __init__(self, query: str):
        self.query = query
        self._lf = _get_langfuse()
        self._trace = None
        self._start = time.perf_counter()

    def __enter__(self):
        if self._lf:
            try:
                self._trace = self._lf.trace(
                    name="rag_query",
                    input=self.query,
                    metadata={"pipeline": "hybrid_rag_v1"},
                )
            except Exception as e:
                logger.warning(f"Langfuse trace start failed: {e}")
        return self

    def __exit__(self, *_):
        elapsed_ms = (time.perf_counter() - self._start) * 1000
        if self._trace:
            try:
                self._trace.update(
                    metadata={"total_latency_ms": round(elapsed_ms, 1)}
                )
                if self._lf:
                    self._lf.flush()
            except Exception as e:
                logger.warning(f"Langfuse trace end failed: {e}")

    @contextlib.contextmanager
    def span(self, name: str) -> Generator:
        """Context manager for one pipeline stage span."""
        span_start = time.perf_counter()
        span_obj = _NoopSpan()
        if self._trace:
            try:
                span_obj = self._trace.span(name=name)
            except Exception:
                pass
        try:
            yield span_obj
        finally:
            elapsed = (time.perf_counter() - span_start) * 1000
            try:
                span_obj.end(metadata={"latency_ms": round(elapsed, 1)})
            except Exception:
                pass
            logger.debug(f"[trace] span={name} latency={elapsed:.1f}ms")

    def log_generation(
        self,
        answer: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        citations: list[str] | None = None,
    ):
        """Log the generation result with token usage and cost."""
        if self._trace:
            try:
                self._trace.update(
                    output=answer,
                    usage={
                        "input": input_tokens,
                        "output": output_tokens,
                        "total": input_tokens + output_tokens,
                        "unit": "TOKENS",
                    },
                    metadata={
                        "cost_usd": cost_usd,
                        "citations": citations or [],
                    },
                )
            except Exception as e:
                logger.warning(f"Langfuse log_generation failed: {e}")

    def log_quality_score(self, score: float, comment: str = ""):
        """Log the LLM-as-judge quality score (1-5) to Langfuse."""
        if self._trace:
            try:
                self._lf.score(
                    trace_id=self._trace.id,
                    name="llm_judge_quality",
                    value=score,
                    comment=comment,
                )
            except Exception as e:
                logger.warning(f"Langfuse score failed: {e}")
        logger.info(f"[quality] score={score:.1f} comment='{comment[:60]}'")
