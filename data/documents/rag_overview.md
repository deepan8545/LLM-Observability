# Retrieval-Augmented Generation: A Technical Overview

## Introduction

Retrieval-Augmented Generation (RAG) is a technique that combines the parametric knowledge of large language models with non-parametric retrieval from an external knowledge base. Introduced by Lewis et al. in 2020, RAG addresses a fundamental limitation of LLMs: their knowledge is frozen at training time and cannot be updated without retraining.

## Core Architecture

A RAG system consists of three main components:

1. **Document Store**: An indexed collection of documents or chunks, typically stored in a vector database. Common choices include Pinecone, Weaviate, ChromaDB, and Neo4j.

2. **Retriever**: A component that takes a user query and returns the most relevant documents. Retrievers can be dense (embedding-based), sparse (BM25/TF-IDF), or hybrid combinations of both.

3. **Generator**: A language model that conditions its output on both the original query and the retrieved documents, producing grounded, cited responses.

## Retrieval Methods

### Dense Retrieval
Dense retrieval encodes both queries and documents into a shared embedding space using a bi-encoder model. At query time, the query embedding is compared against all document embeddings using approximate nearest neighbour search (ANN). Models like OpenAI's text-embedding-3-small and sentence-transformers produce strong embeddings.

### Sparse Retrieval (BM25)
BM25 (Best Match 25) is a probabilistic retrieval function based on TF-IDF. It excels at exact keyword matching, which dense retrieval often misses. BM25 uses two parameters: k1 (term saturation, typically 1.2-2.0) and b (document length normalization, typically 0.75).

### Hybrid Retrieval
Hybrid retrieval combines dense and sparse results using Reciprocal Rank Fusion (RRF). The RRF score for a document d is:

    RRF(d) = Σ 1 / (k + rank_i(d))

where k is a constant (typically 60) and rank_i is the document's rank in result list i. The constant k prevents extremely high scores for top-ranked documents and controls rank decay.

## Reranking

After initial retrieval, a cross-encoder reranker scores each (query, document) pair jointly, rather than independently. This is significantly more accurate than bi-encoder similarity because the model can attend to both the query and document simultaneously. The trade-off is speed: cross-encoders are too slow to run on an entire corpus but fast enough for a candidate set of 20-50 documents.

Popular cross-encoder models include:
- cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, 22M params)
- cross-encoder/ms-marco-MiniLM-L-12-v2 (higher quality)
- Cohere Rerank API (managed, high quality)

## Evaluation Metrics

### Faithfulness
Faithfulness measures whether the generated answer is supported by the retrieved context. A faithfulness score of 1.0 means every claim in the answer can be attributed to the provided documents. This is the most critical metric for preventing hallucination. Production systems should target faithfulness > 0.85.

### Answer Relevancy
Answer relevancy measures whether the generated answer actually addresses the question asked. It is computed by generating hypothetical questions from the answer and measuring their similarity to the original question. Target: > 0.80.

### Context Precision
Context precision measures whether the retrieved chunks are actually relevant to the question. High retrieval recall but low precision means you are including noise in the context window that may confuse the generator. Target: > 0.75.

## Production Considerations

### Chunking Strategy
Chunk size significantly affects retrieval quality. Smaller chunks (256-512 tokens) improve precision but may lose important context. Larger chunks (1024-2048 tokens) preserve context but reduce retrieval precision. Sentence-window retrieval and parent-child chunking are advanced strategies that attempt to retrieve small chunks but pass larger parent chunks to the generator.

### Context Window Management
With reranked top-5 chunks of ~500 tokens each, the context window usage is approximately 2,500 tokens per query. This is well within Claude's 200K context limit, but cost tracking per query becomes important at scale.

### Latency Budget
A typical production RAG query breaks down as:
- Embedding the query: ~50ms
- Vector + BM25 retrieval: ~100ms
- Cross-encoder reranking (top-20 → top-5): ~200ms
- LLM generation (500 output tokens): ~1,500ms
- Total: ~1,850ms (well under a 3s SLA)
