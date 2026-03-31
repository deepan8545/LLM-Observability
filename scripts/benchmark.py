"""
Benchmark + CI regression gate
--------------------------------
Runs a fixed set of test queries through the full pipeline,
measures latency and LLM-as-judge quality, then exits:
  0 = all benchmarks pass (CI green)
  1 = one or more benchmarks fail (CI red — PR blocked)

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --p95-threshold 2000 --quality-threshold 3.0
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

# Windows async fix
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from app.config import settings
from app.observability.judge import judge_sync
from app.observability.cost import record_cost, get_cost_stats

TEST_QUERIES = [
    "What is Reciprocal Rank Fusion and how does it work?",
    "What faithfulness score should production RAG systems target?",
    "How does cross-encoder reranking improve retrieval precision?",
    "What are the three main components of a RAG system?",
    "What is the typical end-to-end latency budget for a RAG query?",
]


def run_pipeline(question: str) -> dict:
    """Run full RAG pipeline for one query, return result + timing."""
    from app.retrieval.hybrid_retriever import HybridRetriever
    from app.retrieval.reranker import rerank
    from app.generation.generator import generate_answer

    retriever = HybridRetriever()

    start = time.perf_counter()
    candidates = retriever.get_relevant_documents(question)
    reranked = rerank(question, candidates)
    result = generate_answer(question, reranked)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "answer": result["answer"],
        "context_used": result.get("context_used", []),
        "latency_ms": elapsed_ms,
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
    }


def run_benchmark(p95_threshold: float, quality_threshold: float):
    logger.info("=" * 55)
    logger.info("Starting benchmark run")
    logger.info(f"p95 threshold: {p95_threshold}ms  |  quality threshold: {quality_threshold}/5")
    logger.info("=" * 55)

    latencies = []
    quality_scores = []
    costs = []

    for i, query in enumerate(TEST_QUERIES):
        logger.info(f"Query {i+1}/{len(TEST_QUERIES)}: {query[:55]}...")

        try:
            result = run_pipeline(query)
            latencies.append(result["latency_ms"])

            cost = record_cost(
                settings.claude_model,
                result["input_tokens"],
                result["output_tokens"],
            )
            costs.append(cost)

            context = " | ".join(result["context_used"][:2])
            judgment = judge_sync(query, result["answer"], context)
            quality_scores.append(judgment["score"])

            logger.info(
                f"  latency={result['latency_ms']:.0f}ms  "
                f"quality={judgment['score']}/5  "
                f"cost=${cost:.5f}"
            )
        except Exception as e:
            logger.error(f"  Pipeline failed: {e}")
            latencies.append(99999)
            quality_scores.append(0)

    # Compute stats
    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)
    p50 = latencies_sorted[int(n * 0.50)]
    p95 = latencies_sorted[min(int(n * 0.95), n - 1)]
    p99 = latencies_sorted[min(int(n * 0.99), n - 1)]
    valid_scores = [s for s in quality_scores if s > 0]
    avg_quality = sum(valid_scores) / len(valid_scores) if valid_scores else 0

    logger.info("=" * 55)
    logger.info("Benchmark Results")
    logger.info(f"  Latency p50:  {p50:.0f}ms")
    logger.info(f"  Latency p95:  {p95:.0f}ms  (threshold: {p95_threshold}ms)")
    logger.info(f"  Latency p99:  {p99:.0f}ms")
    logger.info(f"  Avg quality:  {avg_quality:.2f}/5  (threshold: {quality_threshold}/5)")
    logger.info(f"  Total cost:   ${sum(costs):.5f}")
    logger.info("=" * 55)

    failures = []
    if p95 > p95_threshold:
        failures.append(f"p95 latency {p95:.0f}ms exceeds threshold {p95_threshold}ms")
    if avg_quality < quality_threshold:
        failures.append(f"avg quality {avg_quality:.2f} below threshold {quality_threshold}")

    if failures:
        logger.error("BENCHMARK FAILED")
        for f in failures:
            logger.error(f"  FAIL: {f}")
        sys.exit(1)
    else:
        logger.info("BENCHMARK PASSED — all thresholds met")
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p95-threshold", type=float, default=settings.benchmark_p95_threshold_ms)
    parser.add_argument("--quality-threshold", type=float, default=settings.benchmark_quality_threshold)
    args = parser.parse_args()
    run_benchmark(args.p95_threshold, args.quality_threshold)
