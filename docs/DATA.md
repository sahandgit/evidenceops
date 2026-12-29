# Data provenance and rights
The evaluation uses the official BEIR SciFact archive, downloaded from the TU Darmstadt BEIR distribution. SciFact is a *non-commercial research dataset* under CC BY-NC 2.0 according to AllenAI's dataset terms. The repository includes **no corpus text, claims, raw rows, trained bundle or document identifiers from the dataset**. It includes aggregate benchmark metrics and plots only. The MIT licence applies only to new source code and documentation; it does not override third-party rights. The source archive is explicitly requested by anyone reproducing this non-commercial research benchmark. For a commercial deployment, use a corpus and training data that your organization has rights to use.

- [AllenAI SciFact repository and terms](https://github.com/allenai/scifact)
- Wadden et al., "Fact or Fiction: Verifying Scientific Claims" (EMNLP 2020), [paper](https://aclanthology.org/2020.emnlp-main.609/).
- Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models" (NeurIPS 2021), [paper](https://arxiv.org/abs/2104.08663).
- Source archive: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
- SHA-256: 536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165
- 5,183 documents; 809 queries have positive train labels and 300 have positive test labels. These are BEIR retrieval labels, not every SciFact claim including insufficient evidence.
