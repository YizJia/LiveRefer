"""Independent prefix inference. Each call sees only the observed frames."""

import argparse
import importlib
import json
from pathlib import Path

from PIL import Image

from benchmark import EXAMPLE, PREDICTIONS, grounded, questions


def prefix(root, entry, q):
    source, video = entry["video_source"], entry["video_id"]
    if source not in {"LVOSv2", "EgoMask", "AgiBotWorld", "ScanNet"} or Path(video).name != video or video in {"", ".."}:
        raise ValueError("Invalid video source or identifier")
    path = root / source / video
    end = q["query_frame_index"]
    if end < 0:
        raise ValueError("Invalid query frame")
    if source == "LVOSv2":
        for frame in sorted(path.glob("*.jpg"), key=lambda f: int(f.stem)):
            idx = int(frame.stem)
            if idx > end:
                break
            if idx == end and frame.name != q["query_frame_name"]:
                raise ValueError("Inconsistent query frame name")
            with Image.open(frame) as image:
                yield idx, image.convert("RGB")
            if idx == end:
                return
    else:
        import av

        with av.open(str(path) + ".mp4") as container:
            for idx, frame in enumerate(container.decode(video=0)):
                yield idx, frame.to_image().convert("RGB")
                if idx == end:
                    return
    raise ValueError(f"Query frame {end} unavailable for {video}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=EXAMPLE)
    parser.add_argument("--adapter", help="Python module with a predict function")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.benchmark != EXAMPLE and not args.adapter:
        parser.error("Provide --adapter for your dataset")
    if args.adapter and not args.output:
        parser.error("Provide --output for your adapter")
    output = args.output or PREDICTIONS
    if output.suffix != ".jsonl" or (output.exists() and args.output):
        parser.error("Choose a new .jsonl output file")
    model = importlib.import_module(args.adapter or "inference.example")
    records = []
    for entry, q in questions(args.benchmark):
        if not grounded(q):
            continue
        inputs = {k: q[k] for k in ("question", "options", "question_type",
                                     "target_objects", "query_frame_index")}
        inputs["fps"] = entry["fps"]
        frames = prefix(args.benchmark.parent / "data", entry, q)
        response = model.predict(frames, inputs)
        if not isinstance(response, str):
            raise ValueError("predict must return a string")
        records.append(json.dumps({"question_id": q["question_id"],
                                   "model_response": response}, ensure_ascii=False))
    if not records:
        parser.error("No grounded questions")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} predictions to {output}")


if __name__ == "__main__":
    main()
