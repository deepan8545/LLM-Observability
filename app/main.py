"""
FastAPI application — Project 2 (Observability layer)
------------------------------------------------------
Extends Project 1's /query endpoint with:
  - Full Langfuse trace per request
  - Per-stage latency tracking (p50/p95/p99)
  - Cost-per-request calculation and logging
  - Async LLM-as-judge quality scoring

New endpoints:
  GET /metrics   — live latency percentiles + cost stats
  GET /health    — liveness + readiness
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

from app.config import settings
from app.observability.cost import record_cost, get_cost_stats
from app.observability.judge import judge_async
from app.observability.latency import track_latency, get_all_percentiles
from app.observability.tracer import RAGTrace


# ── Lazy imports from Project 1 ───────────────────────────────────────────────
# These are the same modules you already built. Copy them into this project
# or import them if both projects share a parent package.

def _load_pipeline():
    from app.ingestion.embeddings import get_embeddings       # noqa
    from app.retrieval.hybrid_retriever import HybridRetriever
    from app.retrieval.reranker import rerank
    from app.generation.generator import generate_answer
    return HybridRetriever, rerank, generate_answer


# ── Latency-instrumented pipeline wrappers ────────────────────────────────────

def _make_instrumented_retriever(retriever):
    """Wrap retriever.get_relevant_documents with latency tracking."""
    original = retriever.get_relevant_documents

    @track_latency("retrieval")
    def instrumented(query: str):
        return original(query)

    retriever.get_relevant_documents = instrumented
    return retriever


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    sources: list[str]
    chunks_retrieved: int
    chunks_after_rerank: int
    latency_ms: float
    cost_usd: float


class MetricsResponse(BaseModel):
    latency_percentiles: dict
    cost_stats: dict


class HealthResponse(BaseModel):
    status: str
    model: str
    langfuse_enabled: bool


# ── App lifecycle ─────────────────────────────────────────────────────────────

retriever = None
rerank_fn = None
generate_fn = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, rerank_fn, generate_fn
    logger.info("Starting up RAG + Observability service...")
    try:
        HybridRetriever, rerank, generate_answer = _load_pipeline()
        retriever = _make_instrumented_retriever(HybridRetriever())
        rerank_fn = rerank
        generate_fn = generate_answer
        logger.info("Pipeline initialised with observability instrumentation")
    except FileNotFoundError as e:
        logger.warning(f"Pipeline not ready (run ingestion first): {e}")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Production RAG API — with Observability",
    description="Project 1 RAG pipeline + Project 2 Langfuse tracing, latency tracking, cost-per-request, and LLM-as-judge quality scoring.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if retriever else "retriever_not_ready",
        model=settings.claude_model,
        langfuse_enabled=bool(settings.langfuse_public_key),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """Live latency percentiles and cost statistics."""
    return MetricsResponse(
        latency_percentiles=get_all_percentiles(),
        cost_stats=get_cost_stats(),
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    import time

    if not retriever:
        raise HTTPException(503, detail="Retriever not ready. Run ingestion first.")
    if not request.question.strip():
        raise HTTPException(400, detail="Question cannot be empty.")

    start_total = time.perf_counter()

    with RAGTrace(query=request.question) as trace:

        # 1. Hybrid retrieval (already instrumented with @track_latency)
        with trace.span("retrieval"):
            candidates = retriever.get_relevant_documents(request.question)

        # 2. Cross-encoder reranking
        @track_latency("reranking")
        def _rerank(q, c):
            return rerank_fn(q, c)

        with trace.span("reranking"):
            if request.top_k:
                settings.reranker_top_k = request.top_k
            reranked = _rerank(request.question, candidates)

        # 3. Citation-grounded generation
        @track_latency("generation")
        def _generate(q, c):
            return generate_fn(q, c)

        with trace.span("generation"):
            result = _generate(request.question, reranked)

        total_ms = (time.perf_counter() - start_total) * 1000

        # 4. Cost tracking
        # Token counts come from the generator's last call — access via result metadata
        # If your generator doesn't return tokens, add them to the return dict
        input_tokens = result.get("input_tokens", 0)
        output_tokens = result.get("output_tokens", 0)
        cost = record_cost(settings.claude_model, input_tokens, output_tokens)

        # 5. Log to Langfuse
        trace.log_generation(
            answer=result["answer"],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            citations=result.get("citations", []),
        )

        # 6. Async LLM-as-judge — runs in background, doesn't block response
        context_str = " | ".join(result.get("context_used", [])[:2])

        def _on_score(score: float, reason: str):
            trace.log_quality_score(score, reason)

        judge_async(
            question=request.question,
            answer=result["answer"],
            context=context_str,
            callback=_on_score,
        )

    return QueryResponse(
        question=request.question,
        answer=result["answer"],
        citations=result.get("citations", []),
        sources=result.get("sources", []),
        chunks_retrieved=len(candidates),
        chunks_after_rerank=len(reranked),
        latency_ms=round(total_ms, 1),
        cost_usd=round(cost, 6),
    )
