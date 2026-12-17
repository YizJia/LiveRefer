<h1 align="center">LiveRefer: Towards Object-Centric Streaming Video Understanding</h1>

<p align="center">
  <img alt="Project (Coming Soon)" src="https://img.shields.io/badge/Project-Coming%20Soon-777f89">
  <img alt="Paper (Under Review)" src="https://img.shields.io/badge/Paper-Under%20Review-777f89">
  <a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-087f73"></a>
  <a href="#liverefer-bench"><img alt="Benchmark" src="https://img.shields.io/badge/Benchmark-LiveRefer--Bench-f3b63d"></a>
</p>

<p align="center"><em>This work is currently under review.</em></p>

This repository contains the evaluation toolkit for **LiveRefer-Bench**. The full LiveRefer implementation will follow in a future release.

## Introduction

![A user selects an object at query time. The model must recover its history, describe its current state or predict what happens next.](assets/illustration.webp)

**Abstract.** Existing video multimodal large language models typically reason about holistic scenes and events with access to complete videos, leaving object-centric understanding under streaming video access underexplored. We introduce **Object-Centric Streaming Video Understanding (OC-SVU)**, a task requiring models to answer questions about user-specified objects at arbitrary timestamps in a video stream. We identify query-time instance recovery as the primary challenge of OC-SVU. A model must retain instance-discriminative evidence before it knows which object a future query will refer to, then recover the earlier appearance of that object once the query arrives. To address this challenge, we propose **LiveRefer**, a training-free framework that decouples query-agnostic memory construction from target-conditioned evidence recovery via a Dual Memory Bank and Retrieval-Augmented Propagation. We further introduce **LiveRefer-Bench** to evaluate understanding of object states, relations, and event descriptions through successive queries during streaming. It contains 3,048 question-answer pairs across nine fine-grained tasks covering three temporal categories. Experiments demonstrate that existing generalist, streaming, and object-centric models remain limited on LiveRefer-Bench, particularly for Backward Tracing. LiveRefer-7B improves average multiple-choice accuracy by 9.27 percentage points over the corresponding streaming baseline and achieves the best overall performance among the evaluated methods.

## LiveRefer-Bench

The benchmark spans **454 videos**, **3,048 question–answer pairs** and **nine tasks**. At each query, the model receives a visual prompt on the current frame. It can use only the video observed up to that point.

- **Backward Tracing** — What did the selected object do earlier, and how did its relations change?
- **Real-time Perception** — What is its current state, and where is it relative to other objects?
- **Forward Reasoning** — What is likely to happen to it next?

![Examples of the nine tasks, grouped by temporal category and illustrated with query frames.](assets/liverefer-bench.webp)

The videos come from LVOSv2, Ego4D with EgoMask annotations, ScanNet and AgiBot World 2026.

**Hugging Face download coming soon.** Try the [offline example](#quick-start) or see the [data format](docs/DATA.md).

## Main Results

Selected results from Tables 2 and 3 of the manuscript.

| Model | Input | MCQ accuracy (%) ↑ | ON score (0–5) ↑ |
|:--|:--:|--:|--:|
| Human | — | 94.24 | 4.72 |
| GPT-5.5 | 32 frames | 63.77 | 2.95 |
| Gemini-3.1-Pro | 32 frames | 57.05 | 2.61 |
| FluxMem-7B | 1 fps | 53.44 | 2.60 |
| UniPixel-7B | 16 frames | 56.71 | 2.56 |
| CycleGRPO-4B | 16 frames | 60.88 | 3.05 |
| Baseline-7B | 1 fps | 60.13 | 2.45 |
| LiveRefer-3B | 1 fps | 66.10 | 3.34 |
| **LiveRefer-7B** | 1 fps | **69.40** | **3.48** |

MCQ accuracy pools all multiple-choice questions. Object Narration (ON) averages five criteria scored by GPT-5.5 in the paper.

## Quick Start

From the repository root, use Python 3.12 to run the synthetic example locally. It needs no GPU, model weights or API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
bash scripts/inference.sh
bash scripts/eval_mcq.sh
bash scripts/eval_narration.sh
```

The example tracks a colored square and writes predictions to `outputs/example.jsonl`. The ON command reads illustrative scores supplied with the example. These numbers only verify the workflow.

See the [evaluation guide](docs/EVALUATION.md) to run your own model, score predictions or configure a live judge.

## License & Acknowledgements

We thank the teams behind LVOSv2, Ego4D, EgoMask, ScanNet, AgiBot World and UniPixel. The original datasets remain subject to their respective licenses. This preview includes synthetic examples only.
