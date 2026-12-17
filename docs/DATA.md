# LiveRefer-Bench data format

The [example](../examples/benchmark.json) contains two questions about a synthetic video. Its three JPEGs demonstrate the sparse frame numbering used by LVOSv2. No original dataset frames are required to try the scripts.

## Local layout

Place the annotation file alongside the media directory. The scripts resolve media relative to the annotation file.

```text
LiveRefer-Bench/
├── benchmark.json
└── data/
    ├── LVOSv2/<video_id>/<frame_number>.jpg
    ├── EgoMask/<video_id>.mp4
    ├── AgiBotWorld/<video_id>.mp4
    └── ScanNet/<video_id>.mp4
```

Each item in the JSON array is an independent session with `video_source`, `video_id`, `entry_index`, `fps` and a list of questions in `qa`. Multiple sessions may reference the same video. Reset streaming state between sessions.

## Query frames and targets

- **LVOSv2** uses the number in the JPEG filename as `query_frame_index`. Frame 6 can be the second image in the directory. Match `query_frame_name` exactly.
- **MP4 sources** use a zero-based decoded frame index within the clip. Read the session's `fps` when converting to seconds. EgoMask uses Ego4D video clips.
- **Visual prompts** appear on the query frame. Match tokens such as `<object 7>` in the question and options to keys in `target_objects`. Object IDs can be nonconsecutive. Boxes use `[x, y, width, height]`, points use `[x, y]` and COCO RLE masks use `[height, width]` for their size. Use the original frame coordinates.

## Questions

Preserve `question_id` as a unique string, including leading zeros. Each question has a `task`, a temporal category, a question string, options and an answer list. For `MCQ` the reference is a single option letter. For `Description` the options are empty and the reference describes the target's history.

Keep references and full-video metadata away from the model. See the [evaluation guide](EVALUATION.md) for predictions and scoring.
