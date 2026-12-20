# Evaluation guide

Follow the [Quick Start](../README.md#quick-start) to install the toolkit and set `BENCHMARK` to the path of `benchmark.json`. If you have predictions, go directly to [scoring](#score-existing-predictions).

## Run a model

Create `my_model.py` at the repository root with a `predict(frames, inputs)` function. The runner calls it independently for each question.

- `frames` yields chronological pairs of frame index and RGB Pillow image, ending at the query frame.
- `inputs` contains `question`, `question_type`, `options`, `target_objects`, `query_frame_index` and `fps`. Apply prompts on the query frame only.
- Return one option letter for MCQ or a nonempty description for ON. Normalize free-form MCQ output in your adapter.

```bash
bash scripts/inference.sh --benchmark "$BENCHMARK" \
    --adapter my_model --output outputs/my_model.jsonl
```

This runner implements the independent video-prefix setting. For stateful streaming models, use your own chronological runner and submit the same prediction format. Keep state within a session, reveal each question and target only at its timestamp and never use future frames, even for Forward Reasoning.

## Score existing predictions

Use one JSON object per line. A mixed file can feed both scorers.

```jsonl
{"question_id":"000001","model_response":"A"}
{"question_id":"000002","model_response":"The red square moved to the right."}
```

The scorer reads references from the [benchmark](DATA.md). It rejects duplicate or unknown IDs and requires all eligible questions of the requested type. It counts exclusions separately when targets are missing or a target has no box, point or mask. Prediction files cannot change the ground truth or exclusions.

### Multiple choice

```bash
bash scripts/eval_mcq.sh --benchmark "$BENCHMARK" \
    --predictions outputs/my_model.jsonl
```

The scorer trims whitespace and accepts upper- or lowercase option letters. Invalid responses count as incorrect. Overall accuracy is the percentage of eligible questions answered correctly. Each task also has its own accuracy.

### Object Narration

Live judging is opt-in. Set `OPENAI_API_KEY` and `JUDGE_MODEL` in your environment. The command sends reference and prediction text to the configured API and can incur charges. It makes fresh requests on each run.

```bash
bash scripts/eval_narration.sh --benchmark "$BENCHMARK" \
    --predictions outputs/my_model.jsonl --judge-model "${JUDGE_MODEL:?Set JUDGE_MODEL}"
```

The judge must support JSON output. The [rubric](../evaluation/judge.txt) covers target grounding (TGA), temporal scope (TSC), event coverage (ETC), state and relation fidelity (SRF), and specificity and conciseness (NSC). Each dimension requires an integer from 0 to 5. The final score averages the five dimension means. Incomplete scores stop the run.

The manuscript reports GPT-5.5 results. The evaluation toolkit uses a reformatted judging prompt and requires a single option letter for each MCQ. Exact agreement with the submission-time evaluation has yet to be verified. Report the judge, prompt, input sampling and data version alongside any new results.

## Run the checks

```bash
python -m unittest discover -s tests -v
```
