import csv
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from visionharness.core import workflow_runs
from visionharness.agent.tools import _set_alert_rule
from visionharness.runtime.live_stream import LiveCameraWorker
from visionharness.runtime.pipeline_runner import run_event_pipeline, validate_event_pipeline


def plate_workflow():
    return [
        {"type": "ocr_read"},
        {"type": "log_event", "label": "Plate read"},
        {"type": "if", "field": "ocr_text", "op": "eq", "value": "ABC123", "then": [{"type": "emit_alert"}]},
    ]


class LiveWorkflowTests(unittest.TestCase):
    def test_snapshot_only_action_and_portable_plate_reports(self):
        from docx import Document
        from openpyxl import load_workbook

        worker = LiveCameraWorker("camera-test", "demo.mp4")
        worker.is_running = True
        rule = {"rule_id": "plates", "label": "Plate report"}
        state = worker._new_rule_state()
        worker._rule_states["plates"] = state
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        pipeline = [{"type": "ocr_read"}, {"type": "save_snapshot", "source": "crop"}, {"type": "log_event"}]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(workflow_runs, DATA_DIR=tmp, ALERTS_DIR=tmp),
            patch("visionharness.runtime.live_stream.ALERTS_DIR", tmp),
            patch("visionharness.core.workflow_reports.list_alerts", return_value=[]),
            patch("visionharness.runtime.ocr_reader.is_ocr_available", return_value=True),
            patch("visionharness.runtime.ocr_reader.read_text", return_value={"text": "=00123", "confidence": 0.9}),
            patch.object(worker, "_commit_rule_alert") as alert,
        ):
            passed, result = run_event_pipeline(pipeline, frame, box_xyxy=[4, 4, 28, 28])
            self.assertTrue(passed)
            self.assertTrue(result["trace"][1]["planned"])
            self.assertFalse((Path(tmp) / "workflow-evidence").exists())
            self.assertTrue(worker._finish_pipeline(rule, state, ["car"], 1, time.time(), frame, [5], passed, result))
            alert.assert_not_called()
            run = workflow_runs.list_runs("camera-test", "plates")[0]
            image = Path(tmp) / "workflow-evidence" / run["trace"][1]["image_url"].rsplit("/", 1)[-1]
            self.assertTrue(image.is_file())
            self.assertIsNone(run["alert_id"])

            def report(filename, **options):
                response = _set_alert_rule(
                    {"action": "export_report", "filename": filename, "ocr_only": True, **options},
                    {"session_id": "camera-test"},
                )
                self.assertEqual(response["status"], "exported")
                return response

            workbook = report("plates.xlsx")
            book = load_workbook(workbook["path"], read_only=True)
            try:
                cell = tuple(book.active.iter_rows(min_row=2, max_row=2))[0][5]
                self.assertEqual((cell.value, cell.data_type), ("=00123", "s"))
            finally:
                book.close()
            word = report("plates.docx")
            self.assertEqual((word["rows"], word["images_embedded"]), (1, 1))
            self.assertEqual(len(Document(word["path"]).inline_shapes), 1)
            for extension in ("md", "txt", "csv"):
                self.assertEqual(report(f"plates.{extension}")["rows"], 1)
            self.assertEqual(report("alerts.xlsx", alerts_only=True)["rows"], 0)
            self.assertEqual(report("old.txt", end_date="2000-01-01")["rows"], 0)

    def test_draft_survives_between_turns_and_arming_is_repeatable(self):
        worker = LiveCameraWorker("camera-test", "demo.mp4")
        worker.spec.detector.classes = ["car"]
        plan = {"classes": ["car"], "per_track": True, "pipeline": [{"type": "log_event"}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(workflow_runs, "DATA_DIR", tmp), (
            patch("visionharness.agent.tools.LiveStreamRegistry.get", return_value=worker)
        ), patch("visionharness.runtime.live_stream.update_live_alert_rules"):
            implicit = _set_alert_rule(
                {"action": "add", "per_track": True, "pipeline": [{"type": "log_event"}]},
                {"session_id": "camera-test"},
            )
            self.assertIn("explicit trigger classes", implicit["error"])
            saved = _set_alert_rule({"action": "save_draft", **plan}, {"session_id": "camera-test"})
            draft = {"draft_id": saved["draft_id"]}
            self.assertEqual(_set_alert_rule({"action": "get_draft", **draft}, {"session_id": "camera-test"})["config"], plan)
            wrong_session = _set_alert_rule({"action": "get_draft", **draft}, {"session_id": "other-camera"})
            self.assertIn("error", wrong_session)
            validated = _set_alert_rule({"action": "validate", **draft}, {"session_id": "camera-test"})
            self.assertEqual(validated["status"], "validated")
            self.assertEqual(worker.list_alert_rules(), [])
            armed = _set_alert_rule({"action": "add", **draft}, {"session_id": "camera-test"})
            repeated = _set_alert_rule({"action": "add", **draft}, {"session_id": "camera-test"})
            self.assertEqual(armed["status"], "armed")
            self.assertEqual(repeated["status"], "already_armed")
            self.assertEqual(len(worker.list_alert_rules()), 1)

    def test_two_queued_tracks_keep_separate_crops_logs_and_alerts(self):
        worker = LiveCameraWorker("camera-test", "demo.mp4")
        worker.is_running = True
        rule = {
            "rule_id": "plates", "label": "Plate watch", "pipeline": plate_workflow(),
            "unique_tracks_only": True, "per_track": True, "cooldown_sec": 2,
        }
        state = worker._new_rule_state()
        worker._rule_states[rule["rule_id"]] = state
        frame = np.zeros((32, 64, 3), dtype=np.uint8)
        frame[:, 32:] = 255
        both_finished = threading.Event()
        read_started = threading.Event()
        release_read = threading.Event()

        def read_crop(crop, **kwargs):
            if not crop[0, 0, 0]:
                read_started.set()
                if not release_read.wait(30):
                    raise TimeoutError("Did not receive the second test event")
                return {"text": "abc123", "confidence": 0.9}
            return {"text": "ABC1234", "confidence": 0.8}

        original_record = workflow_runs.record_run

        def record(*args, **kwargs):
            run_id = original_record(*args, **kwargs)
            if args[3] == [22]:
                both_finished.set()
            return run_id

        with tempfile.TemporaryDirectory() as tmp, (
            patch.multiple(workflow_runs, DATA_DIR=tmp, ALERTS_DIR=tmp, record_run=record)
        ), patch("visionharness.runtime.ocr_reader.is_ocr_available", return_value=True), (
            patch("visionharness.runtime.ocr_reader.read_text", side_effect=read_crop)
        ), patch.object(worker, "_commit_rule_alert", return_value="alert-1") as alert:
            worker._queue_track_pipeline(rule, state, ["car"], time.time(), frame, [11], frame, [0, 0, 31, 31])
            try:
                self.assertTrue(read_started.wait(30))
                worker._queue_track_pipeline(rule, state, ["car"], time.time(), frame, [22], frame, [32, 0, 63, 31])
            finally:
                release_read.set()
            self.assertTrue(both_finished.wait(30))
            self.assertEqual(alert.call_count, 1)
            self.assertEqual(alert.call_args.kwargs["track_ids"], [11])
            runs = workflow_runs.list_runs("camera-test", "plates")
            self.assertEqual([run["track_ids"] for run in runs], [[22], [11]])
            self.assertEqual([run["alert_id"] for run in runs], [None, "alert-1"])
            export = workflow_runs.export_logs("camera-test", "plates", "plates.csv")
            with open(export["path"], encoding="utf-8-sig", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual([item["ocr_text"] for item in rows], ["abc123", "ABC1234"])

    def test_memory_only_compares_prior_runs_and_expires(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        steps = [
            {"type": "remember", "key": "seen"},
            {"type": "if_recent", "key": "seen", "seconds": 5, "then": [{"type": "emit_alert"}]},
        ]
        _, first = run_event_pipeline(steps, frame, event_timestamp=10.0)
        _, repeat = run_event_pipeline(steps, frame, event_timestamp=13.0, track_memory=first["track_memory"])
        _, expired = run_event_pipeline(steps, frame, event_timestamp=20.0, track_memory=first["track_memory"])
        _, other_track = run_event_pipeline(steps, frame, event_timestamp=13.0)
        self.assertFalse(first["emit_alert"])
        self.assertTrue(repeat["emit_alert"])
        self.assertFalse(expired["emit_alert"])
        self.assertFalse(other_track["emit_alert"])

    def test_plate_comparison_ignores_separators_but_requires_full_match(self):
        from visionharness.runtime.pipeline_runner import _matches_condition

        self.assertTrue(_matches_condition("W 1771 TX", "W#1771TX", "alnum_eq"))
        self.assertFalse(_matches_condition("W 1771 TX4", "W#1771TX", "alnum_eq"))

    def test_failed_alert_preserves_workflow_log(self):
        worker = LiveCameraWorker("camera-test", "demo.mp4")
        worker.is_running = True
        rule = {"rule_id": "inspection", "label": "Inspection"}
        state = worker._new_rule_state()
        worker._rule_states["inspection"] = state
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        passed, result = run_event_pipeline([{"type": "log_event"}, {"type": "emit_alert"}], frame)
        with tempfile.TemporaryDirectory() as tmp, patch.object(workflow_runs, "DATA_DIR", tmp), (
            patch.object(worker, "_commit_rule_alert", side_effect=OSError("Cannot write snapshot"))
        ):
            worker._finish_pipeline(rule, state, ["bottle"], 1, time.time(), frame, [5], passed, result)
            run = workflow_runs.list_runs("camera-test", "inspection")[0]
        self.assertEqual(run["status"], "error")
        self.assertIsNone(run["alert_id"])
        self.assertEqual(run["logs"][0]["label"], "Alert")
        self.assertEqual(run["trace"][-1]["error"], "Cannot write snapshot")

    def test_legacy_pipeline_alert_and_invalid_branch(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        passed, result = run_event_pipeline([{"type": "update_card"}], frame, card_callback=lambda _: None)
        self.assertTrue(passed)
        self.assertTrue(result["legacy_alert"])
        plan = plate_workflow()
        plan[-1]["then"] = [{"type": "write_xlsx"}]
        self.assertIn("unsupported type", validate_event_pipeline(plan))


if __name__ == "__main__":
    unittest.main()
