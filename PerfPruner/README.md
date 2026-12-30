# PerfPruner

**Beyond Attention and Similarity: Performance-Grounded Visual Token Pruning**

ICLR 2027 · [OpenReview](https://openreview.net/forum?id=ZKdBab2WX6) · [Paper (PDF)](https://openreview.net/pdf?id=ZKdBab2WX6) · [All projects](../README.md)

Shishen Gu, Ruobei Zhang, Boen Wang, Jiequan Cui, Qingshan Xu, Beier Zhu, and Richang Hong

**Release status** — This directory links to the paper and summarizes the experiments. Code, checkpoints and a pinned environment are pending release.

## How PerfPruner works

PerfPruner estimates how much each visual token contributes to the likelihood of a correct response. We measure this contribution by masking different subsets of tokens on a small training set, then train a lightweight predictor to estimate token importance on new inputs.

At inference time, the predictor scores tokens without access to a reference answer. A score-constrained determinantal point process (SDPP) selects a diverse subset of high-scoring tokens, reducing redundancy while keeping the underlying multimodal model frozen.

## Training and evaluation

- **Training data.** We use one 12K-example training subset to train the predictor across token budgets. The evaluation benchmarks are held out. See the [paper and author discussion](https://openreview.net/forum?id=ZKdBab2WX6) for details on the training subset and token-level supervision.
- **Backbones.** The experiments include Qwen2-VL-7B and LLaVA-1.5-7B. The backbone stays frozen while the lightweight predictor learns from response-likelihood scores.
- **Evaluation.** The main evaluation spans 12 benchmarks across safety, hallucination, general understanding, reasoning VQA, text-rich VQA/OCR, and chart and diagram understanding. For large-resolution Qwen2-VL-7B inputs, we evaluate budgets of 512, 256, 128 and 64 retained visual tokens.

## Environment and data availability

PerfPruner uses its own training and evaluation pipeline. Keep its Python environment and data separate from OOD-VTP. The SafeBench CSV and dependency pins in OOD-VTP apply only to that project.

The training subset, evaluation data and installation scripts are not included in this directory.

## Citation

```bibtex
@inproceedings{gu2027perfpruner,
  title     = {Beyond Attention and Similarity: Performance-Grounded Visual Token Pruning},
  author    = {Gu, Shishen and Zhang, Ruobei and Wang, Boen and Cui, Jiequan and Xu, Qingshan and Zhu, Beier and Hong, Richang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=ZKdBab2WX6}
}
```
