"""
LLM-as-judge quality scorer
-----------------------------
Scores each RAG response on a 1-5 scale using Claude as the judge.
Runs asynchronously in a background thread so it never adds latency
to the user-facing request.

Score rubric:
    5 = Fully answers the question, all citations correct, zero hallucination
    4 = Mostly correct, minor gaps or slightly imprecise citations
    3 = Partially answers, some accuracy issues
    2 = Significant problems — wrong facts, missing citations, off-topic
    1 = Wrong or hallucinated answer
"""
import concurrent.futures
import json
import re
from typing import Callable

import anthropic
from loguru import logger

from app.config import settings

_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

JUDGE_PROMPT = """You are an expert evaluator of RAG (Retrieval-Augmented Generation) system responses.

Evaluate the following response on a scale of 1-5 using this rubric:
5 = Fully answers the question, all citations correct, zero hallucination
4 = Mostly correct, minor gaps or slightly imprecise citations
3 = Partially answers, some accuracy issues
2 = Significant problems — wrong facts, missing citations, off-topic
1 = Wrong or hallucinated answer

Question: {question}

Retrieved context (first 800 chars):
{context}

System answer:
{answer}

Return ONLY valid JSON, nothing else:
{{"score": <number 1-5>, "reason": "<one sentence explanation>"}}"""


def _call_judge(question: str, answer: str, context: str) -> dict:
    """Synchronous judge call — runs in background thread."""
    if not settings.anthropic_api_key:
        return {"score": 0, "reason": "No API key configured"}

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context[:800],
        answer=answer[:600],
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        message = client.messages.create(
            model=settings.claude_model,
            max_tokens=200,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(raw)
        score = float(result.get("score", 0))
        reason = result.get("reason", "")
        logger.info(f"[judge] score={score} reason='{reason[:80]}'")
        return {"score": score, "reason": reason}
    except Exception as e:
        logger.warning(f"LLM judge failed: {e}")
        return {"score": 0, "reason": f"Judge error: {e}"}


def judge_async(
    question: str,
    answer: str,
    context: str,
    callback: Callable[[float, str], None] | None = None,
) -> concurrent.futures.Future:
    """
    Run the judge in a background thread.
    Optional callback(score, reason) is called when complete.
    Returns a Future so the caller can await if needed.
    """
    def _run():
        result = _call_judge(question, answer, context)
        if callback:
            try:
                callback(result["score"], result["reason"])
            except Exception as e:
                logger.warning(f"Judge callback failed: {e}")
        return result

    return _executor.submit(_run)


def judge_sync(question: str, answer: str, context: str) -> dict:
    """Synchronous version — use only in benchmarks/eval, not request handlers."""
    return _call_judge(question, answer, context)
