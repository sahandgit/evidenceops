# EvidenceOps
**Evaluation-driven scientific evidence retrieval and ML serving.**

An AI-assisted engineering portfolio project exploring the full lifecycle from dataset ingestion to model deployment. It tackles an important problem in retrieval-augmented AI: do not return confident-looking evidence when the retrieval model is uncertain. It provides an evidence-grounded retrieval layer, not a full LLM or scientific fact-checker.

```text
Versioned corpus -> BM25 | char TF-IDF | latent SVD -> candidate union
                -> learned hard-negative ranking / reciprocal rank fusion
                -> independent selection and calibration -> selective evidence
                -> tested artifact -> integrity check -> FastAPI -> telemetry
                                -> release gate / rollback
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
evidenceops download
evidenceops benchmark
python -m pytest -q
evidenceops query --model models/champion.joblib --manifest models/manifest.json 'Molecular hydration depends on intermolecular interactions.'
```

The benchmark requires the separately downloaded *non-commercial* SciFact data; see [data terms](docs/DATA.md). The repository has no source abstracts, queries, or trained binaries. Unit tests use synthetic local fixtures.

## Deploy locally

```bash
export EVIDENCEOPS_MODEL=models/champion.joblib
export EVIDENCEOPS_SHA256="$(python -c 'import json;print(json.load(open("models/manifest.json"))["sha256"])')"
uvicorn evidenceops.api:production_app --factory --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' -d '{"query":"Molecular hydration depends on intermolecular interactions.","top_k":10}'
curl -s http://127.0.0.1:8000/metrics
```

Swagger UI: http://127.0.0.1:8000/docs. Dockerfile and GitHub Actions test matrix are provided. Do not use untrusted joblib models or expose the local service publicly without authentication and operational hardening. The API returns exact source excerpts with IDs, or an explicit abstention; it does not generate scientific verdicts. Citation relevance is not entailment.

## Real benchmark results

Five retrieval methods plus a compute-adaptive cascade were evaluated on **5,183 documents, 566 ranker-training queries, 121 selection queries, 122 calibration queries and 300 held-out queries**. 11,911 hard-negative/positive candidate pairs trained the reranker.

| Method | nDCG@10 | Recall@10 | MRR@10 | p95 retrieval latency (ms) |
|---|---:|---:|---:|---:|
| BM25 | 0.609 | 0.736 | 0.577 | 5.63 |
| Character TF-IDF | 0.601 | 0.749 | 0.561 | 42.46 |
| Latent SVD | 0.270 | 0.378 | 0.244 | 4.29 |
| RRF | 0.554 | 0.783 | 0.490 | 44.16 |
| **Learned hybrid** | **0.661** | **0.793** | **0.626** | 41.14 |
| Compute cascade | 0.638 | 0.765 | 0.607 | 31.86 |

The validated learned ranker improves nDCG@10 by 8.5% relative to BM25 in this experiment. The adaptive cascade sends 74% of held-out queries down its cheaper lexical path, with ~23% lower p95 retrieval latency than the learned ranker, but nDCG drops ~0.022. The validation tolerance was 0.01, so this negative independent generalization finding is an important limitation rather than a hidden result. Latency is CPU/machine-specific; not a production SLA.

At the frozen calibration threshold of 0.895, the learned serving champion achieved a **93.4% hit rate among 136 accepted test queries** (45.3% coverage); the non-selective hit rate was 81.0%. It abstained on the remaining 164 queries. This is evidence retrieval quality, not truth or entailment. It is not a calibrated uncertainty probability or a guaranteed precision target.

![Held-out benchmark and risk coverage](results/benchmark.png)
![Latency tradeoff](results/latency.png)

## Engineering validation

- 15 unit/integration tests passed, including ranking, independent splits, abstention, exact evidence spans, API contracts, cache eviction, model integrity, release gate and rollback.
- Validation-gated registry backed by byte-checked SHA-256 artifacts; test metrics are intentionally excluded from promotion logic.
- The measured service benchmark exercises 80 requests through FastAPI TestClient with 4 workers, compares cold and repeated requests, and validates model promotion, response version and telemetry. Measured cold/warm p95 latency was 100.5/23.0 ms (77.1% reduction) with 40/40 cache hits on the repeated workload; 94.5 requests/s in this in-process benchmark. These are not network service or production load-test guarantees.
- Local, bounded cache and SQLite telemetry; no raw queries retained. Docker/remote CI are supplied for reproducibility, not claimed as deployed production environments.

Run the service workload with:

```bash
python scripts/service_benchmark.py
```

See [methodology and limits](docs/METHOD.md), [data provenance](docs/DATA.md), [model card](docs/MODEL_CARD.md), aggregate benchmark report and figure in `results/`. MIT code license; dataset terms separate.
