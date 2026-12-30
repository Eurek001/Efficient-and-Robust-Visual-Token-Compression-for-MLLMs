# Efficient and Robust Visual Token Compression for MLLMs

We study how to reduce the number of visual tokens in multimodal large language models (MLLMs) while preserving answer quality and improving robustness.

| Project | Paper | Venue | Resources |
| --- | --- | --- | --- |
| **[PerfPruner](./PerfPruner/)** | [Beyond Attention and Similarity: Performance-Grounded Visual Token Pruning](https://openreview.net/forum?id=ZKdBab2WX6) | ICLR 2027 | [Method and experiments](./PerfPruner/README.md) · Code pending |
| **[OOD-VTP](./OOD-VTP/)** | [Visual Token Compression Enhances Robustness of MLLMs](https://doi.org/10.1145/3767308.3835289) | ACM MM 2026 | [Setup and evaluation](./OOD-VTP/README.md) · Code available |

## Getting started

```bash
git clone https://github.com/Eurek001/Efficient-and-Robust-Visual-Token-Compression-for-MLLMs.git
cd Efficient-and-Robust-Visual-Token-Compression-for-MLLMs
```

Each project has its own datasets, environment and citation. Follow the README in the directory for the paper you want to reproduce.

- **[OOD-VTP](./OOD-VTP/)** uses the distance between visual tokens and the language feature space to identify out-of-distribution tokens. Start with the [SafeBench setup](./OOD-VTP/README.md#environment).
- **[PerfPruner](./PerfPruner/)** learns to predict which visual tokens contribute to the likelihood of a correct response. See the [training and evaluation setup](./PerfPruner/README.md#training-and-evaluation).
