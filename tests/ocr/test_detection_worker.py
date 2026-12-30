import json
import os
import unittest
import weakref
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import Mock, call, patch

from PIL import Image

from vntts.ocr import detection_worker as worker
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection
from vntts.ocr.timeout import OCRPreviewCancelled


def successful_worker(connection, directory, *_paths):
    connection.send_bytes(b"ready")
    while connection.recv_bytes(16) == b"run":
        root = Path(directory)
        request = json.loads((root / "request.json").read_text())
        width, height = request["size"]
        if len((root / "image.raw").read_bytes()) != width * height * 3:
            raise ValueError("Invalid RGB payload")
        (root / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "dialogue_text_present": False,
                    "lines": [
                        {
                            "box": {
                                "left": 0.1,
                                "top": 0.2,
                                "width": 0.7,
                                "height": 0.1,
                            },
                            "text": "Hello world",
                            "confidence": 99,
                        }
                    ],
                }
            )
        )
        connection.send_bytes(b"done")


def result_worker(connection, directory, *_paths, results):
    connection.send_bytes(b"ready")
    path = Path(directory) / "result.json"
    for result in results:
        if connection.recv_bytes(16) != b"run":
            return
        path.write_text(json.dumps(result))
        connection.send_bytes(b"done")
    connection.recv_bytes(16)


def hanging_worker(connection, directory, *_paths):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    sleep(60)


def startup_hanging_worker(connection, directory, *_paths):
    sleep(60)


def crashing_worker(connection, directory, *_paths):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    os._exit(17)


def partial_worker(connection, directory, *_paths):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    (Path(directory) / "result.json").write_text('{"ok":')
    os._exit(18)


class TextDetectionWorkerTest(unittest.TestCase):
    def setUp(self):
        self.owner = worker.TextDetectionWorker(
            "detector.onnx",
            "recognizer.onnx",
            timeout_seconds=1,
            startup_timeout_seconds=3,
        )
        self.addCleanup(self.owner.close)
        self.image = Image.new("RGBA", (200, 100), "white")

    def test_prepare_loads_models_without_pixels_and_reuses_worker(self):
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.prepare()
            pid = self.owner.pid
            self.assertIsNotNone(pid)
            self.assertFalse((Path(self.owner._directory.name) / "image.raw").exists())
            detection = self.owner.detect(self.image)
            self.assertEqual(self.owner.pid, pid)
            self.assertEqual(detection.lines[0].text, "Hello world")

    def test_first_detection_can_join_a_slow_model_start(self):
        starting = Event()
        original_wait = self.owner._wait

        def wait(token, check):
            if token == b"ready":
                starting.set()
                sleep(0.2)
            original_wait(token, check)

        self.owner.timeout_seconds = 0.1
        with (
            patch.object(worker, "_worker_main", successful_worker),
            patch.object(self.owner, "_wait", side_effect=wait),
        ):
            preparation = Thread(target=self.owner.prepare)
            preparation.start()
            try:
                self.assertTrue(starting.wait(3))
                pid = self.owner.pid
                detection = self.owner.detect(self.image)
                self.assertEqual(self.owner.pid, pid)
                self.assertEqual(detection.lines[0].text, "Hello world")
            finally:
                preparation.join(3)

    def test_cancelled_preparation_never_spawns(self):
        stop = Event()
        stop.set()
        with self.assertRaises(OCRPreviewCancelled):
            self.owner.prepare(cancel_event=stop)
        self.assertIsNone(self.owner.pid)

    def test_reuses_process_and_returns_immutable_normalized_lines(self):
        with patch.object(worker, "_worker_main", successful_worker):
            first = self.owner.detect(self.image)
            pid = self.owner.pid
            self.assertEqual(self.owner.detect(self.image), first)
        self.assertEqual(first.lines[0].text, "Hello world")
        self.assertEqual(first.lines[0].box.left, 0.1)
        self.assertEqual(self.owner.pid, pid)
        self.assertTrue(self.owner._process.is_alive())

    def test_identical_pixels_reuse_result_without_another_worker_request(self):
        with patch.object(worker, "_worker_main", successful_worker):
            first = self.owner.detect(self.image)
            with patch.object(
                self.owner._connection,
                "send_bytes",
                wraps=self.owner._connection.send_bytes,
            ) as send:
                self.assertIs(self.owner.detect(self.image.copy()), first)
                self.assertIs(self.owner.detect(self.image.convert("RGB")), first)
                send.assert_not_called()

    def test_cursor_cycle_reuses_only_exact_frames_with_matching_options(self):
        frames = [
            Image.new("RGB", self.image.size, (level, 10, 20)) for level in range(3)
        ]
        region = DialogRegion(0, 0.1, 1, 0.8)
        with patch.object(worker, "_worker_main", successful_worker):
            results = [self.owner.detect(frame, detailed=True) for frame in frames]
            with patch.object(
                self.owner._connection,
                "send_bytes",
                wraps=self.owner._connection.send_bytes,
            ) as send:
                for frame, expected in zip(frames, results, strict=True):
                    self.assertIs(
                        self.owner.detect(frame.copy(), detailed=True), expected
                    )
                send.assert_not_called()
                self.owner.detect(frames[0], detailed=True, allowed_region=region)
                changed = frames[0].copy()
                changed.putpixel((0, 0), (1, 10, 20))
                self.owner.detect(changed, detailed=True)
                self.assertEqual(send.call_count, 2)

    def test_recent_frame_cache_evicts_least_recently_used_and_dies_with_worker(self):
        with patch.object(worker, "_worker_main", successful_worker):
            frames = [
                Image.new("RGB", self.image.size, (level, 10, 20))
                for level in range(worker._RECENT_DETECTIONS + 1)
            ]
            results = [self.owner.detect(frame) for frame in frames[:-1]]
            self.assertIs(self.owner.detect(frames[0]), results[0])
            self.owner.detect(frames[-1])
            self.assertIs(self.owner.detect(frames[0]), results[0])
            self.assertIsNot(self.owner.detect(frames[1]), results[1])
            self.owner._process.terminate()
            self.owner._process.join(2)
            self.assertIsNot(self.owner.detect(frames[0]), results[0])

    def test_detail_and_standard_detection_reuse_their_own_results(self):
        with patch.object(worker, "_worker_main", successful_worker):
            standard = self.owner.detect(self.image)
            detail = self.owner.detect(self.image, detailed=True)
            self.assertIsNot(standard, detail)
            request = json.loads(
                (Path(self.owner._directory.name) / "request.json").read_text()
            )
            self.assertIs(request["detailed"], True)
            with patch.object(self.owner._connection, "send_bytes") as send:
                self.assertIs(self.owner.detect(self.image), standard)
                self.assertIs(self.owner.detect(self.image, detailed=True), detail)
                send.assert_not_called()

    def test_changing_anecdote_detection_invalidates_the_same_frame(self):
        with patch.object(worker, "_worker_main", successful_worker):
            region = DialogRegion(0, 0, 1, 1)
            first = self.owner.detect(self.image, allowed_region=region)
            second = self.owner.detect(
                self.image, allowed_region=region, detect_anecdotes=False
            )
            self.assertIsNot(first, second)
            request = json.loads(
                (Path(self.owner._directory.name) / "request.json").read_text()
            )
            self.assertFalse(request["detect_anecdotes"])
            self.assertIsNot(
                self.owner.detect(self.image, allowed_region=region), second
            )

    def test_pixel_dimension_and_region_changes_require_new_detection(self):
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(self.image)
            changed = self.image.copy()
            changed.putpixel((0, 0), (254, 255, 255, 255))
            resized = Image.frombytes(
                "RGB", (100, 200), changed.convert("RGB").tobytes()
            )
            region = DialogRegion(0.1, 0.2, 0.7, 0.5)
            with patch.object(
                self.owner._connection,
                "send_bytes",
                wraps=self.owner._connection.send_bytes,
            ) as send:
                self.owner.detect(changed)
                self.owner.detect(resized)
                self.owner.detect(resized, allowed_region=region)
                self.owner.detect(resized, allowed_region=region, covered_region=region)
                self.owner.detect(
                    resized,
                    allowed_region=region,
                    covered_region=region,
                    dialogue_region=region,
                )
                self.assertEqual(send.call_args_list, [call(b"run")] * 5)

    def test_cached_result_cannot_bypass_cancellation_or_close(self):
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(self.image)
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(OCRPreviewCancelled):
                self.owner.detect(self.image, cancel_event=cancelled)
            self.owner.close()
            self.assertIsNone(self.owner._detections)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                self.owner.detect(self.image)

    def test_cancel_pending_during_cached_query_discards_worker_and_result(self):
        digest = worker.sha256
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(self.image)

            def cancel_after_hash(pixels):
                value = digest(pixels)
                self.owner.cancel_pending()
                return value

            with patch.object(worker, "sha256", side_effect=cancel_after_hash):
                with self.assertRaises(OCRPreviewCancelled):
                    self.owner.detect(self.image)
            self.assertIsNone(self.owner._detections)
            self.assertIsNone(self.owner.pid)
            self.assertEqual(self.owner.detect(self.image).lines[0].text, "Hello world")

    def test_timeout_during_cached_query_does_not_return_previous_result(self):
        digest = worker.sha256
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(self.image)
            elapsed = [0.0]

            def slow_hash(pixels):
                value = digest(pixels)
                elapsed[0] += self.owner.timeout_seconds + 1
                return value

            with (
                patch.object(worker, "monotonic", side_effect=lambda: elapsed[0]),
                patch.object(worker, "sha256", side_effect=slow_hash),
                self.assertRaises(TimeoutError),
            ):
                self.owner.detect(self.image)
            self.assertIsNone(self.owner._detections)
            self.assertIsNone(self.owner.pid)

    def test_dead_worker_restarts_even_when_pixels_are_identical(self):
        with patch.object(worker, "_worker_main", successful_worker):
            expected = self.owner.detect(self.image)
            old_pid = self.owner.pid
            self.owner._process.terminate()
            self.owner._process.join(2)
            self.assertEqual(self.owner.detect(self.image), expected)
            self.assertNotEqual(self.owner.pid, old_pid)

    def test_worker_exit_during_hash_invalidates_a_returning_frame(self):
        digest = worker.sha256
        with patch.object(worker, "_worker_main", successful_worker):
            first = self.owner.detect(self.image)
            self.owner.detect(Image.new("RGB", self.image.size, "black"))

            def stop_after_hash(pixels):
                result = digest(pixels)
                self.owner._process.terminate()
                self.owner._process.join(2)
                return result

            with (
                patch.object(worker, "sha256", side_effect=stop_after_hash),
                self.assertRaisesRegex(RuntimeError, "worker exited"),
            ):
                self.owner.detect(self.image)
            self.assertIsNone(self.owner.pid)
            self.assertIsNot(self.owner.detect(self.image), first)

    def test_failed_request_discards_cached_detection(self):
        response = {"ok": True, "lines": []}
        responses = (
            response | {"dialogue_text_present": True},
            response | {"dialogue_text_present": 0},
        )
        target = partial(result_worker, results=responses)
        with patch.object(worker, "_worker_main", target):
            self.assertEqual(
                self.owner.detect(self.image), ScreenTextDetection((), True)
            )
            old_pid = self.owner.pid
            directory = Path(self.owner._directory.name)
            with self.assertRaisesRegex(RuntimeError, "Invalid dialogue text"):
                self.owner.detect(Image.new("RGB", self.image.size, "black"))
        self.assertIsNone(self.owner._detections)
        self.assertIsNone(self.owner.pid)
        self.assertIsNone(self.owner._directory)
        self.assertFalse(directory.exists())
        with patch.object(worker, "_worker_main", successful_worker):
            self.assertEqual(self.owner.detect(self.image).lines[0].text, "Hello world")
        self.assertNotEqual(self.owner.pid, old_pid)

    def test_serializes_allowed_and_covered_regions_separately(self):
        region = DialogRegion(0.1, 0.2, 0.7, 0.5)
        covered_region = DialogRegion(0.2, 0.3, 0.5, 0.2)
        dialogue_region = DialogRegion(0.2, 0.4, 0.5, 0.1)
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(
                self.image,
                allowed_region=region,
                covered_region=covered_region,
                dialogue_region=dialogue_region,
            )
            request = json.loads(
                (Path(self.owner._directory.name) / "request.json").read_text()
            )
        self.assertEqual(request["allowed_region"], region.to_json())
        self.assertEqual(request["covered_region"], covered_region.to_json())
        self.assertEqual(request["dialogue_region"], dialogue_region.to_json())

    def test_serializes_absent_regions_as_null(self):
        with patch.object(worker, "_worker_main", successful_worker):
            self.owner.detect(self.image)
            request = json.loads(
                (Path(self.owner._directory.name) / "request.json").read_text()
            )
        self.assertIsNone(request["allowed_region"])
        self.assertIsNone(request["covered_region"])
        self.assertIsNone(request["dialogue_region"])

    def test_child_drops_request_data_before_waiting_for_more_work(self):
        refs = []

        def detect(image, **_options):
            result = ScreenTextDetection(())
            refs.extend((weakref.ref(image), weakref.ref(result)))
            return result

        def requests():
            yield b"run"
            self.assertEqual(len(refs), 2)
            self.assertTrue(all(ref() is None for ref in refs))
            yield b"stop"

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "image.raw").write_bytes(bytes(3))
            (root / "request.json").write_text(
                json.dumps(
                    {
                        "size": [1, 1],
                        "allowed_region": None,
                        "detect_anecdotes": False,
                        "detailed": False,
                    }
                )
            )
            connection = Mock()
            connection.recv_bytes.side_effect = requests()
            with patch("vntts.ocr.detection.ScreenTextDetector") as detector:
                detector.return_value.detect = detect
                worker._worker_main(connection, directory, "det", "rec")
            self.assertTrue(json.loads((root / "result.json").read_text())["ok"])

    def test_request_image_rejects_truncated_or_oversized_raw_pixels(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "image.raw"
            for length in (5, 7):
                path.write_bytes(bytes(length))
                with (
                    self.subTest(length=length),
                    self.assertRaisesRegex(ValueError, "image payload"),
                ):
                    worker._read_request_image(path, 2, 1)

    def test_child_validates_and_passes_allowed_region(self):
        region = DialogRegion(0.1, 0.2, 0.7, 0.5)
        for value in (region.to_json(), None, {"left": -1}):
            with self.subTest(value=value), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "request.json").write_text(
                    json.dumps(
                        {
                            "size": [1, 1],
                            "allowed_region": value,
                            "detect_anecdotes": True,
                            "detailed": False,
                        }
                    )
                )
                (root / "image.raw").write_bytes(b"\0\0\0")
                connection = Mock()
                connection.recv_bytes.side_effect = [b"run", b"stop"]
                with patch("vntts.ocr.detection.ScreenTextDetector") as detector:
                    detector.return_value.detect.return_value = ScreenTextDetection(())
                    worker._worker_main(connection, directory, "det", "rec")
                result = json.loads((root / "result.json").read_text())
                if value == {"left": -1}:
                    self.assertFalse(result["ok"])
                    detector.return_value.detect.assert_not_called()
                else:
                    self.assertTrue(result["ok"])
                    self.assertEqual(
                        detector.return_value.detect.call_args.kwargs["allowed_region"],
                        region if value is not None else None,
                    )
                    self.assertIsNone(
                        detector.return_value.detect.call_args.kwargs["covered_region"]
                    )

    def test_child_validates_and_passes_covered_region(self):
        allowed_region = DialogRegion(0.1, 0.2, 0.7, 0.5)
        covered_region = DialogRegion(0.2, 0.3, 0.5, 0.2)
        for value in (covered_region.to_json(), None, {"left": -1}):
            with self.subTest(value=value), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "request.json").write_text(
                    json.dumps(
                        {
                            "size": [1, 1],
                            "allowed_region": allowed_region.to_json(),
                            "covered_region": value,
                            "detect_anecdotes": False,
                            "detailed": True,
                        }
                    )
                )
                (root / "image.raw").write_bytes(bytes(3))
                connection = Mock()
                connection.recv_bytes.side_effect = [b"run", b"stop"]
                with patch("vntts.ocr.detection.ScreenTextDetector") as detector:
                    detector.return_value.detect.return_value = ScreenTextDetection(())
                    worker._worker_main(connection, directory, "det", "rec")
                result = json.loads((root / "result.json").read_text())
                if value == {"left": -1}:
                    self.assertFalse(result["ok"])
                    detector.return_value.detect.assert_not_called()
                else:
                    self.assertTrue(result["ok"])
                    self.assertEqual(
                        detector.return_value.detect.call_args.kwargs,
                        {
                            "allowed_region": allowed_region,
                            "covered_region": covered_region
                            if value is not None
                            else None,
                            "dialogue_region": None,
                            "detect_anecdotes": False,
                            "detailed": True,
                        },
                    )

    def test_child_validates_dialogue_region_and_preserves_detected_presence(self):
        region = DialogRegion(0.1, 0.7, 0.8, 0.3)
        for value in (region.to_json(), None, {"left": -1}, True):
            with self.subTest(value=value), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "request.json").write_text(
                    json.dumps(
                        {
                            "size": [1, 1],
                            "allowed_region": None,
                            "dialogue_region": value,
                            "detect_anecdotes": True,
                            "detailed": False,
                        }
                    )
                )
                (root / "image.raw").write_bytes(bytes(3))
                connection = Mock()
                connection.recv_bytes.side_effect = [b"run", b"stop"]
                with patch("vntts.ocr.detection.ScreenTextDetector") as detector:
                    detector.return_value.detect.return_value = ScreenTextDetection(
                        (), True
                    )
                    worker._worker_main(connection, directory, "det", "rec")
                result = json.loads((root / "result.json").read_text())
                if value in ({"left": -1}, True):
                    self.assertFalse(result["ok"])
                    detector.return_value.detect.assert_not_called()
                else:
                    self.assertTrue(result["ok"])
                    self.assertIs(result["dialogue_text_present"], True)
                    self.assertEqual(result["lines"], [])
                    self.assertEqual(
                        detector.return_value.detect.call_args.kwargs[
                            "dialogue_region"
                        ],
                        region if value is not None else None,
                    )

    def test_worker_response_requires_strict_boolean_presence(self):
        responses = [
            {"ok": True, "lines": [], "dialogue_text_present": presence}
            for presence in (True, False, None, 0, 1, "false", [], {})
        ]
        responses.append({"ok": True, "lines": []})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            for result in responses:
                with self.subTest(result=result):
                    path.write_text(json.dumps(result))
                    presence = result.get("dialogue_text_present")
                    if type(presence) is bool:
                        self.assertEqual(
                            worker._read_detection_result(path, lambda: 1.0),
                            ScreenTextDetection((), presence),
                        )
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "Invalid dialogue text"
                        ):
                            worker._read_detection_result(path, lambda: 1.0)

    def test_inference_timeout_reaps_process_and_next_request_recovers(self):
        with patch.object(worker, "_worker_main", hanging_worker):
            with self.assertRaisesRegex(TimeoutError, "detection timed out"):
                self.owner.detect(self.image)
        self.assertIsNone(self.owner.pid)
        self.assertIsNone(self.owner._directory)
        with patch.object(worker, "_worker_main", successful_worker):
            self.assertEqual(self.owner.detect(self.image).lines[0].text, "Hello world")

    def test_startup_timeout_reaps_process(self):
        self.owner.startup_timeout_seconds = 0.1
        with patch.object(worker, "_worker_main", startup_hanging_worker):
            with self.assertRaisesRegex(TimeoutError, "startup timed out"):
                self.owner.detect(self.image)
        self.assertIsNone(self.owner.pid)
        self.assertIsNone(self.owner._directory)

    def test_crash_and_partial_result_never_reuse_stale_output(self):
        for target in (crashing_worker, partial_worker):
            with (
                self.subTest(target=target.__name__),
                patch.object(worker, "_worker_main", target),
            ):
                with self.assertRaises((RuntimeError, EOFError)):
                    self.owner.detect(self.image)
                self.assertIsNone(self.owner.pid)

    def test_cancel_interrupts_active_and_queued_requests(self):
        errors = []

        def detect():
            try:
                self.owner.detect(self.image)
            except Exception as error:
                errors.append(error)

        with patch.object(worker, "_worker_main", hanging_worker):
            threads = [Thread(target=detect) for _ in range(2)]
            for thread in threads:
                thread.start()
            deadline = monotonic() + 3
            while self.owner.pid is None and monotonic() < deadline:
                sleep(0.01)
            self.owner.cancel_pending()
            for thread in threads:
                thread.join(3)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(errors), 2)
        self.assertTrue(all(isinstance(error, OCRPreviewCancelled) for error in errors))
        self.assertIsNone(self.owner.pid)

    def test_close_interrupts_hung_inference_and_removes_temporary_files(self):
        errors = []

        def detect():
            try:
                self.owner.detect(self.image)
            except Exception as error:
                errors.append(error)

        with patch.object(worker, "_worker_main", hanging_worker):
            thread = Thread(target=detect)
            thread.start()
            deadline = monotonic() + 3
            while self.owner.pid is None and monotonic() < deadline:
                sleep(0.01)
            directory = self.owner._directory.name
            started = monotonic()
            self.owner.close()
            thread.join(3)
        self.assertLess(monotonic() - started, 3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(Path(directory).exists())
        self.assertIsInstance(errors[0], OCRPreviewCancelled)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.owner.detect(self.image)

    def test_precancelled_request_and_invalid_dimensions_do_not_spawn(self):
        cancelled = Event()
        cancelled.set()
        self.owner.cancel_event = cancelled
        with self.assertRaises(OCRPreviewCancelled):
            self.owner.detect(self.image)
        self.assertIsNone(self.owner.pid)
        with self.assertRaises(ValueError):
            self.owner.detect(Image.new("RGB", (0, 0)))

    def test_invalid_timeouts_are_rejected(self):
        for timeout in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                worker.TextDetectionWorker("det", "rec", timeout_seconds=timeout)

    def test_per_call_cancel_event_does_not_poison_a_new_reading_run(self):
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(OCRPreviewCancelled):
            self.owner.detect(self.image, cancel_event=cancelled)
        self.assertIsNone(self.owner.pid)
        with patch.object(worker, "_worker_main", successful_worker):
            lines = self.owner.detect(self.image, cancel_event=Event())
        self.assertEqual(lines.lines[0].text, "Hello world")


if __name__ == "__main__":
    unittest.main()
