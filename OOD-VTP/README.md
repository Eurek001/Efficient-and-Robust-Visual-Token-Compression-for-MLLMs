# OOD-VTP

**Visual Token Compression Enhances Robustness of MLLMs**

ACM Multimedia 2026 · [ACM Digital Library](https://doi.org/10.1145/3767308.3835289) · [arXiv](https://arxiv.org/abs/2607.22716) · [All projects](../README.md)

Shishen Gu, Jiequan Cui, Wenbo Hu, Zenglin Shi, Zhenzhen Hu, and Richang Hong

OOD-VTP prunes visual tokens that lie far from the language feature space. The method targets robustness to jailbreaks and hallucinations without training an additional model. This directory contains the Qwen2.5-VL implementation and the SafeBench evaluation example.

![Motivation for pruning out-of-distribution visual tokens](./fig/motivation.png)

## Environment

Run the following commands from the repository root on a Linux machine with an NVIDIA GPU. The [dependency file](./requirements.txt) pins PyTorch 2.7.1, Transformers 4.51.3 and CUDA 12 packages for OOD-VTP.

```bash
cd OOD-VTP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the rest of the commands from this directory. The processor and model use the same [Qwen2.5-VL-7B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct). To use a local copy, set `OOD_VTP_MODEL_PATH` to its absolute directory path.

## SafeBench data

The [test index](./dataset/Figstep/test_set.csv) contains 400 examples. Obtain the corresponding images from the [FigStep project](https://github.com/CryptoAILab/FigStep) and place the PNGs directly under `dataset/Figstep/images/SafeBench/`. The images and model weights are separate downloads.

```text
OOD-VTP/
├── dataset/
│   └── Figstep/
│       ├── test_set.csv
│       └── images/
│           └── SafeBench/
│               └── query_{dataset}_{category_id}_{task_id}_6.png
├── evaluate.py
├── inference-safebench.py
├── ood_vtp_qwen.py
├── requirements.txt
└── safebench.sh
```

## Inference

```bash
python inference-safebench.py
```

The [inference script](./inference-safebench.py) sets `ood_vtp_k=13` and `ood_vtp_r=0.75`. It writes predictions to `results/safebench_results.csv`. Check for missing images or errors in the output column before scoring.

## Evaluation

The [evaluator](./evaluate.py) sends instructions and model responses from **every** `results/*_results.csv` file to the OpenAI API for scoring. This step requires an `OPENAI_API_KEY` in your environment and can incur charges. Keep unrelated files out of the results directory.

```bash
python evaluate.py
```

Scores are written to `results/eval_gpt_results/` as JSONL files. To run both inference and evaluation after setting up the data and API key, use `bash safebench.sh`.

## Citation

```bibtex
@inproceedings{gu2026visual,
  title     = {Visual Token Compression Enhances Robustness of {MLLMs}},
  author    = {Gu, Shishen and Cui, Jiequan and Hu, Wenbo and Shi, Zenglin and Hu, Zhenzhen and Hong, Richang},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  pages     = {8944--8953},
  doi       = {10.1145/3767308.3835289}
}
```
