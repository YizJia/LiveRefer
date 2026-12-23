<h1 align="center">LiveRefer: Towards Object-Centric Streaming Video Understanding</h1>

<p align="center">
  <img alt="Project Page (Coming Soon)" src="https://img.shields.io/badge/Project_Page-Coming%20Soon-777f89">
  <a href="https://arxiv.org/abs/2612.33881"><img alt="Paper (arXiv)" src="https://img.shields.io/badge/Paper-arXiv-B31B1B"></a>
  <a href="https://huggingface.co/datasets/yzjiaINcv/LiveRefer-Bench"><img alt="LiveRefer-Bench on Hugging Face" src="https://img.shields.io/badge/Hugging_Face-LiveRefer--Bench-f3b63d"></a>
  <a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-087f73"></a>
</p>

## Overview

A user points to an object in a live video and asks, *“Where was it a minute ago?”* The model must recover the object's history using only what it has seen so far. We call this task **Object-Centric Streaming Video Understanding (OC-SVU)**.

> [!NOTE]
> The LiveRefer [paper](https://arxiv.org/abs/2612.33881), [benchmark](https://huggingface.co/datasets/yzjiaINcv/LiveRefer-Bench), and evaluation toolkit are publicly available. We will release the source code for the LiveRefer method in a future update.

![An object is selected at query time. Questions ask about its past, present or likely future.](assets/illustration.webp)

### LiveRefer

**LiveRefer** is a training-free framework for OC-SVU. Before a query arrives, the **Dual Memory Bank** stores visual context and keyframes. Once the user selects an object, **Retrieval-Augmented Propagation** retrieves relevant frames and traces the object across them.

![LiveRefer stores visual context and keyframes, retrieves earlier views of the selected object, and propagates its mask.](assets/liverefer.webp)

### LiveRefer-Bench

[**LiveRefer-Bench**](https://huggingface.co/datasets/yzjiaINcv/LiveRefer-Bench) covers nine tasks across **Backward Tracing**, **Real-time Perception** and **Forward Reasoning**. Eight use multiple choice. **Object Narration** asks for the object's history in the model's own words.

![Examples of all nine tasks, with question times and target objects marked on the video frames.](assets/liverefer-bench.webp)

## Main Results

At 1 fps, **LiveRefer-7B** improves multiple-choice accuracy by **9.27 percentage points** and Object Narration score by **1.03 points** over its streaming baseline.

The [paper](https://arxiv.org/abs/2612.33881) reports results on 3,048 questions across 454 videos. The two baselines adapt UniPixel to streaming input without the LiveRefer memory and retrieval modules.

| Model | Input | MCQ accuracy (%) ↑ | ON score (0–5) ↑ |
|:--|:--:|--:|--:|
| Human | — | 94.24 | 4.72 |
| **Proprietary models** | | | |
| GPT-6-Astra | 32 frames | 68.08 | 3.30 |
| Gemini-4-Neon | 32 frames | 66.83 | 3.31 |
| **Open-source generalist models** | | | |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 32 frames | 50.65 | 2.48 |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 32 frames | 63.58 | 3.19 |
| [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 32 frames | 54.19 | 2.49 |
| **Streaming video models** | | | |
| [StreamForest-7B](https://github.com/MCG-NJU/StreamForest) | 1 fps | 48.24 | 2.39 |
| [FluxMem-7B](https://github.com/ShareLab-SII/FluxMem) | 1 fps | 53.44 | 2.60 |
| [SimpleStream-8B](https://github.com/EvolvingLMMs-Lab/SimpleStream) | 1 fps | 46.12 | 2.25 |
| **Object-centric models** | | | |
| [UniPixel-7B](https://github.com/PolyU-ChenLab/UniPixel) | 16 frames | 56.71 | 2.56 |
| [CycleGRPO-4B](https://github.com/devinxzhang/CycleGRPO) | 16 frames | 60.87 | 3.05 |
| **Object-centric streaming models** | | | |
| Baseline-3B | 1 fps | 56.55 | 2.34 |
| **LiveRefer-3B** | 1 fps | 66.10 | 3.34 |
| Baseline-7B | 1 fps | 60.13 | 2.45 |
| **LiveRefer-7B** | 1 fps | **69.40** | **3.48** |

Bold scores indicate the best result in each column among the models shown. Human scores are included for reference.

Fixed frame counts refer to samples from the video up to each query. Streaming models process frames chronologically at the indicated rate. MCQ accuracy pools all multiple-choice questions. Object Narration (ON) averages [five criteria](evaluation/judge.txt) scored by GPT-5.5 in the paper.

## Quick Start

### 1. Installation

```bash
git clone https://github.com/YizJia/LiveRefer.git
cd LiveRefer
conda create -n liverefer python=3.10 -y
conda activate liverefer
python -m pip install -r requirements.txt
```

### 2. Data Preparation

Follow the [Hugging Face guide](https://huggingface.co/datasets/yzjiaINcv/LiveRefer-Bench#getting-started) to download the annotations and prepare the media. Keep `benchmark.json` alongside the `data/` directory. From the LiveRefer repository root, set the annotation path.

```bash
export BENCHMARK="/path/to/LiveRefer-Bench/benchmark.json"
```

If you already have [JSONL predictions](docs/EVALUATION.md#score-existing-predictions), skip to [Evaluation](#4-evaluation). Scoring only needs the annotations and predictions.

### 3. Inference

Create `my_model.py` in the repository root and implement [`predict(frames, inputs)`](docs/EVALUATION.md#run-a-model). The runner processes each question independently and supplies frames up to the query time. Apply visual prompts only on the query frame. Return one option letter for MCQ or a description for ON.

```bash
bash scripts/inference.sh --benchmark "$BENCHMARK" \
    --adapter my_model --output outputs/my_model.jsonl
```

For models that retain state across queries, use your own [streaming loop](docs/EVALUATION.md#run-a-model) and save predictions in the same JSONL format.

### 4. Evaluation

**Multiple choice.** Score predictions locally.

```bash
bash scripts/eval_mcq.sh --benchmark "$BENCHMARK" \
    --predictions outputs/my_model.jsonl
```

**Object Narration.** Set `OPENAI_API_KEY` and `JUDGE_MODEL` in your environment. Each run sends reference and prediction text to the judge and may incur API charges.

```bash
bash scripts/eval_narration.sh --benchmark "$BENCHMARK" \
    --predictions outputs/my_model.jsonl --judge-model "${JUDGE_MODEL:?Set JUDGE_MODEL}"
```

See the [evaluation guide](docs/EVALUATION.md) for the streaming protocol, scoring rules and differences from the paper's evaluation.

## Citation

If you find LiveRefer or LiveRefer-Bench useful in your research, please consider citing our paper.

```bibtex
@misc{jia2026liverefer,
  title         = {{LiveRefer}: Towards Object-Centric Streaming Video Understanding},
  author        = {Yizhen Jia and Zhiyuan Qi and Yue Feng and Qijia Lu
                   and Zheshuo Chen and Cong Pan and Huazhu Fu
                   and Wentong Li and Jie Qin},
  year          = {2026},
  eprint        = {2612.33881},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.33881},
  doi           = {10.48550/arXiv.2612.33881}
}
```

## License & Acknowledgments

We thank the teams behind [UniPixel](https://github.com/PolyU-ChenLab/UniPixel), LVOSv2, Ego4D, EgoMask, ScanNet and AgiBot World. Each dataset retains its own [license and access terms](https://huggingface.co/datasets/yzjiaINcv/LiveRefer-Bench#license-and-acknowledgments).
