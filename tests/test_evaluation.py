import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import av
from PIL import Image

from benchmark import EXAMPLE, questions
from evaluation.score import DIMS, align, mcq, narration, validate_scores
from inference.run import prefix


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.entry, self.q), (_, self.on) = questions(EXAMPLE)

    def test_sparse_frames_stop_at_query(self):
        frames = prefix(EXAMPLE.parent / "data", self.entry, self.q)
        self.assertEqual([i for i, _ in frames], [1, 6])

    def test_missing_frame_is_an_error(self):
        with self.assertRaises(ValueError):
            list(prefix(EXAMPLE.parent / "data", self.entry, dict(self.q, query_frame_index=3)))

    def test_mp4_stops_at_query(self):
        clip = self.root / "clip.mp4"
        with av.open(str(clip), "w") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.codec_context.width = stream.codec_context.height = 32
            for i in range(3):
                frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (i * 90, 0, 0)))
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        for source in ("Ego4D", "AgiBotWorld", "ScanNet"):
            with self.subTest(source=source):
                folder = self.root / source
                folder.mkdir()
                (folder / clip.name).write_bytes(clip.read_bytes())
                entry = dict(video_source=source, video_id="clip")
                frames = prefix(self.root, entry, dict(query_frame_index=1))
                self.assertEqual([idx for idx, _ in frames], [0, 1])

    def test_rejects_invalid_video_sources(self):
        for source in ("EgoMask", "unknown"):
            with self.subTest(source=source):
                entry = dict(video_source=source, video_id="clip")
                with self.assertRaisesRegex(ValueError, "Invalid video source"):
                    next(prefix(self.root, entry, dict(query_frame_index=1)))

    def test_invalid_answers_stay_in_denominator(self):
        pairs = [(self.q, s) for s in ["a", "A person walked away.", "A or B", "C", None]]
        result = mcq(pairs + [(dict(self.q, task="another"), "A")])
        self.assertEqual((result["correct"], result["invalid"], result["accuracy"]), (2, 4, 33.33))

    def test_prediction_cannot_override_reference_or_exclusion(self):
        row = dict(question_id="000001", answer=["B"], model_response="B", status="excluded")
        path = self.root / "predictions.jsonl"
        path.write_text(json.dumps(row))
        pairs, excluded = align(EXAMPLE, path, "MCQ")
        self.assertEqual((mcq(pairs)["correct"], excluded), (0, 0))

    def test_incomplete_or_duplicate_ids_fail(self):
        path = self.root / "predictions.jsonl"
        for ids in [[], ["000001", "000001"], ["bad"], ["000002"]]:
            path.write_text("".join(json.dumps(dict(question_id=k, model_response="A")) + "\n"
                                    for k in ids))
            with self.assertRaises(ValueError):
                align(EXAMPLE, path, "MCQ")

    def test_invalid_judge_outputs(self):
        for scores in [{"TGA": 5}, *[dict.fromkeys(DIMS, i) for i in [9, -1, True, 2.5]]]:
            with self.assertRaises(ValueError):
                validate_scores(scores)

    def test_live_request_uses_only_reference_and_response(self):
        api = MagicMock()
        create = api.OpenAI.return_value.chat.completions.create
        message = create.return_value.choices[0].message
        message.content = json.dumps(dict.fromkeys(DIMS, 3))
        with patch.dict("sys.modules", {"openai": api}):
            metrics = narration([(self.on, "test prediction")], "test-judge")
        payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload, {"reference": self.on["answer"][0],
                                   "prediction": "test prediction"})
        self.assertEqual(metrics["overall"], 3)

    def test_offline_scores_bound_to_text(self):
        response = "The red square moved to the right."
        result = narration([(self.on, response)], None)
        self.assertEqual(result["overall"], 4.2)
        for q, pred in [(self.on, "changed"), (dict(self.on, answer=["new"]), response)]:
            with self.assertRaises(ValueError):
                narration([(q, pred)], None)
