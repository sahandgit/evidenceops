# Model card: EvidenceOps learned hybrid retrieval
**Purpose:** evidence selection for scientific literature; no clinical, legal or other high-stakes verdicts. The user receives one or more exact source spans or an abstention. The score is a ranker's confidence proxy, not a probability of scientific truth.

**Training:** 11,911 candidate pairs from 566 queries; logistic regression with class weighting on heterogeneous lexical and latent scores. Validation selection and calibration use independent query subsets; the official held-out 300 query set is not used for development.

**Performance:** nDCG@10 0.6606, recall@10 0.7931. BM25 nDCG@10 0.6088. Test accepted hit-rate@10 0.9338 on 136 queries, 45.3% acceptance coverage. The learned ranker uses more computation than BM25. Compute cascade ablation saves p95 latency but exceeds selection tolerance on test; not promoted.

**Limitations:** scientific retrieval labels are incomplete and non-commercial; topical and language distribution limited; corpus may contain outdated claims; evidence retrieval alone does not support entailment or generation. No guaranteed acceptance precision. Do not use as a direct scientific, financial, or medical decision system.

**Deployment:** the local service requires a trusted bundle digest, returns model identifiers and records numeric telemetry. No network user security or data retention policy is supplied. Multi-process/horizontal deployments need external registry and cache controls. Every hosted production use requires rights-cleared data, operational validation, risk review and human oversight.
