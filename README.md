# LLM Evaluation Framework

An AI-assisted, offline evaluation toolkit for recorded LLM and RAG responses. It uses Python's standard library for runtime and pytest for tests. It does not call an LLM, detect hallucinations, or judge semantic correctness.

## Architecture

```mermaid
flowchart LR
    A[Recorded responses + labeled references] --> B[Input validation]
    B --> C[Answer and retrieval metrics]
    B --> D[Recorded latency and cost]
    C --> E[JSON report]
    D --> E
    E --> F[Optional baseline regression gate]
```

## Quick start

Python 3.11+ recommended. From the repository root:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m evalkit examples/cases.json --output report.json --k 3
python -m evalkit examples/cases.json --output report.json --baseline examples/sample-report.json --tolerance 0.01
```

The final command returns exit code 1 if a quality metric drops by more than the absolute tolerance. Use the same labeled cases and retrieval cutoff when comparing runs. The checker verifies IDs, schema version and k, but does not verify that reference texts or relevance labels are unchanged; preserve the dataset separately. Latency and cost are reported, not gated.

## Metrics

- Normalized exact match: equality of case-folded word token sequences.
- Token F1: harmonic mean of token precision and recall, counting repeated tokens.
- Recall@k: fraction of unique relevant document IDs appearing within the first k positions.
- MRR@k: reciprocal rank of the first relevant document, or zero if none is found.
- Mean and nearest-rank p95 latency, from user-provided latency observations.
- Total USD cost from recorded per-case values, summed using Decimal.

The example dataset has three synthetic cases, with illustrative timings and costs. Its report is reproducible, but does not demonstrate actual provider performance. Exact match and token F1 are lexical proxies; paraphrases may score poorly, and fluent false claims can score well. A reference answer is not a substitute for source-grounded factuality checks.

## Data format

Each case must have a unique string `id`, string `answer`, nonempty `reference`, ranked list `retrieved_ids`, nonempty list `relevant_ids`, nonnegative finite `latency_ms`, and nonnegative finite `cost_usd` (decimal strings recommended). See `examples/cases.json`. Only evaluate data you are authorized to use; never commit confidential prompts or responses.

## Validation and roadmap

13 local tests passed; the sample CLI report was generated locally. A GitHub Actions configuration is included but has not been run remotely. Future work: dataset hashes, validated baseline schemas, multiple acceptable references, labeled factuality and citation checks, human review, statistical uncertainty, and real provider benchmarking with cost and privacy controls.

This is an AI-assisted educational starter; understand and extend it before describing the work in interviews.
