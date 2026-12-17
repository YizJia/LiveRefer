"""Score model responses against a separate benchmark file."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from string import ascii_uppercase

from benchmark import EXAMPLE, PREDICTIONS, grounded, questions

DIMS = ("TGA", "TSC", "ETC", "SRF", "NSC")


def align(benchmark, predictions, kind):
    refs = {q["question_id"]: q for _, q in questions(benchmark)}
    responses = {}
    for line in predictions.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["question_id"]
        if key in responses or key not in refs:
            raise ValueError(f"Duplicate or unknown question ID: {key}")
        responses[key] = row["model_response"]
    subset = [q for q in refs.values() if q["question_type"] == kind]
    pairs = []
    for q in subset:
        if not grounded(q):
            continue
        key = q["question_id"]
        if key not in responses:
            raise ValueError(f"Missing prediction for {key}")
        if len(q["answer"]) != 1 or not isinstance(q["answer"][0], str) or not q["answer"][0].strip():
            raise ValueError(f"Invalid reference for {key}")
        pairs.append((q, responses[key]))
    if not pairs:
        raise ValueError(f"No eligible {kind} questions")
    return pairs, len(subset) - len(pairs)


def mcq(pairs):
    results = []
    tasks = defaultdict(list)
    invalid = 0
    for q, response in pairs:
        options = ascii_uppercase[:len(q["options"])]
        answer = q["answer"][0]
        if len(answer) != 1 or answer not in options:
            raise ValueError(f"Invalid answer for {q['question_id']}")
        letter = response.strip().upper() if isinstance(response, str) else ""
        if len(letter) != 1 or letter not in options:
            invalid += 1
        results.append(letter == answer)
        tasks[q["task"]].append(results[-1])
    return dict(correct=sum(results), invalid=invalid, accuracy=round(100 * mean(results), 2),
                per_task={k: round(100 * mean(v), 2) for k, v in tasks.items()})


def validate_scores(scores):
    if (not isinstance(scores, dict) or set(scores) != set(DIMS) or
            any(type(v) is not int or not 0 <= v <= 5 for v in scores.values())):
        raise ValueError("Expected five integer scores in [0, 5]")
    return scores


def narration(pairs, judge_model):
    if any(not isinstance(r, str) or not r.strip() for _, r in pairs):
        raise ValueError("Every narration needs a nonempty response")
    if judge_model:
        from openai import OpenAI

        client = OpenAI()
        prompt = Path(__file__).with_name("judge.txt").read_text(encoding="utf-8")
    else:
        fixture = json.loads(Path("examples/judgment.json").read_text(encoding="utf-8"))
    judgments = {}
    for q, response in pairs:
        key = q["question_id"]
        texts = dict(reference=q["answer"][0], prediction=response)
        if judge_model:
            result = client.chat.completions.create(
                model=judge_model, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": prompt},
                          {"role": "user", "content": json.dumps(texts)}])
            scores = json.loads(result.choices[0].message.content)
        else:
            if key != fixture["question_id"] or texts != fixture["texts"]:
                raise ValueError("Offline scores apply only to the unchanged example")
            scores = fixture["scores"]
        judgments[key] = validate_scores(scores)
    averages = {d: mean(s[d] for s in judgments.values()) for d in DIMS}
    return dict(judge=judge_model or "illustration only", dimensions=averages,
                overall=round(mean(averages.values()), 3), scores=judgments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["mcq", "narration"])
    parser.add_argument("--benchmark", type=Path, default=EXAMPLE)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--judge-model", help="Enable paid API calls for narration")
    args = parser.parse_args()
    if args.benchmark != EXAMPLE and args.predictions == PREDICTIONS:
        parser.error("Supply --predictions for your benchmark")
    if args.mode == "mcq" and args.judge_model:
        parser.error("--judge-model applies only to narration")
    if args.mode == "narration" and args.benchmark != EXAMPLE and not args.judge_model:
        parser.error("Supply --judge-model to enable live judging for a custom benchmark")
    kind = "MCQ" if args.mode == "mcq" else "Description"
    pairs, excluded = align(args.benchmark, args.predictions, kind)
    metrics = mcq(pairs) if args.mode == "mcq" else narration(pairs, args.judge_model)
    print(json.dumps(dict(count=len(pairs), excluded=excluded, **metrics), indent=2))


if __name__ == "__main__":
    main()
