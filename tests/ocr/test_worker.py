import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from vntts.ocr import worker as ocr_worker
from vntts.ocr.pipeline import recognize_dialog_image_result
from vntts.ocr.regions import DialogRegion, OCRRegions


def successful_worker(connection, directory, *configuration):
    root = Path(directory)
    connection.send_bytes(b"ready")
    while connection.recv_bytes(16) == b"run":
        request = json.loads((root / "request.json").read_text())
        text = "Speaker" if request["psm"] == 7 else "Hello world"
        data = dict(
            level=[5],
            page_num=[1],
            block_num=[1],
            par_num=[1],
            line_num=[1],
            word_num=[1],
            left=[0],
            top=[0],
            width=[100],
            height=[20],
            conf=[95],
            text=[text],
        )
        (root / "result.json").write_text(
            json.dumps({"ok": True, "text": text, "data": data, "version": "test"})
        )
        connection.send_bytes(b"done")


def hanging_worker(connection, directory, *configuration):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    sleep(60)


def sparse_worker(connection, directory, *configuration):
    root = Path(directory)
    connection.send_bytes(b"ready")
    while connection.recv_bytes(16) == b"run":
        request = json.loads((root / "request.json").read_text())
        if request.get("sparse"):
            if configuration[-1] == "hang":
                sleep(60)
            result = {"ok": True, "text": "I ...", "confidence": 42}
        else:
            result = {"ok": True, "text": "", "data": {"text": [], "conf": []}}
        (root / "result.json").write_text(json.dumps(result))
        connection.send_bytes(b"done")


def crashing_worker(connection, directory, *configuration):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    os._exit(17)


def partial_result_worker(connection, directory, *configuration):
    connection.send_bytes(b"ready")
    connection.recv_bytes(16)
    (Path(directory) / "result.json").write_text('{"ok":')
    os._exit(18)


class PersistentOCRTest(unittest.TestCase):
    def setUp(self):
        self.owner = ocr_worker.PersistentOCR()
        self.addCleanup(self.owner.close)
        self.image = Image.new("L", (200, 100), "white")
        self.regions = OCRRegions(
            DialogRegion(0, 0, 1, 0.3), DialogRegion(0, 0.4, 1, 0.6)
        )

    def recognize(self, **options):
        return self.owner.recognize(self.image, ocr_regions=self.regions, **options)

    def sparse_image(self):
        ImageDraw.Draw(self.image).rectangle((20, 52, 23, 75), fill="black")

    def recognize_native(self, image=None, language="eng", **options):
        with patch.object(ocr_worker, "_shared_service", return_value=self.owner):
            return ocr_worker.recognize_native_dialogue(
                self.image if image is None else image, language, **options
            )

    def test_native_dialogue_preserves_geometry_and_grayscale_levels(self):
        for background, foreground, expected in (
            ((24, 48, 72), (80, 100, 120), (211, 159)),
            ((180, 180, 180), (80, 100, 120), (180, 96)),
        ):
            with self.subTest(background=background):
                image = Image.new("RGB", (137, 23), background)
                image.putpixel((8, 9), foreground)
                original = image.tobytes()
                with patch.object(
                    self.owner,
                    "_run_request",
                    return_value={
                        "text": "I\n...\n?",
                        "data": {"text": [], "conf": []},
                    },
                ) as request:
                    self.assertEqual(
                        self.recognize_native(image, "rus"), ("I ... ?", 0)
                    )
                (processed, _check, options), _kwargs = request.call_args
                self.assertEqual(processed.mode, "L")
                self.assertEqual(processed.size, image.size)
                self.assertEqual(processed.getpixel((0, 0)), expected[0])
                self.assertEqual(processed.getpixel((8, 9)), expected[1])
                self.assertEqual(image.tobytes(), original)
                self.assertEqual(
                    options, {"language": "rus", "psm": 6, "text": True, "data": True}
                )
                request.assert_called_once()

    def test_native_dialogue_uses_shared_cleanup_and_measured_confidence(self):
        with patch.object(
            self.owner,
            "_run_request",
            return_value={
                "text": " I\n agree. | ",
                "data": {"text": ["I", "agree.", "|"], "conf": [90, 70, 0]},
            },
        ):
            text, confidence = self.recognize_native()
        self.assertEqual(text, "I agree.")
        self.assertAlmostEqual(confidence, (90 + 70 * 5) / 6)

    def test_native_dialogue_reuses_worker_with_regular_ocr(self):
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            self.recognize()
            pid = self.owner.pid
            self.assertEqual(self.recognize_native(), ("Hello world", 95))
            self.assertEqual(self.owner.pid, pid)

    def test_native_dialogue_cancellation_reaps_worker(self):
        self.assert_inference_cancelled(self.recognize_native, hanging_worker)

    def test_native_dialogue_cancellation_leaves_queued_ocr_running(self):
        started = Event()
        queued = Event()
        cancelled = Event()
        wait = self.owner._wait

        def wait_for_worker(token, check):
            if token == b"done" and not started.is_set():
                started.set()
                self.assertTrue(queued.wait(3), "regular OCR did not enter the queue")
                cancelled.set()
            wait(token, check)

        def regular_cancelled():
            queued.set()
            return False

        with (
            patch.object(ocr_worker, "_worker_main", successful_worker),
            patch.object(self.owner, "_wait", side_effect=wait_for_worker),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            active = executor.submit(self.recognize_native, cancelled=cancelled.is_set)
            try:
                self.assertTrue(started.wait(3), "native dialogue OCR did not start")
                regular = self.recognize(cancelled=regular_cancelled)
            finally:
                queued.set()
            with self.assertRaises(ocr_worker.OCRPreviewCancelled):
                active.result(timeout=3)
        self.assertEqual(regular.text, "Hello world")

    def test_precancelled_dialogue_band_skips_crop_preparation(self):
        self.owner.configure_sparse_model("prepared-model")
        cancelled = Event()
        cancelled.set()
        with (
            patch.object(ocr_worker, "_shared_service", return_value=self.owner),
            patch("vntts.ocr.sparse.isolate_dialogue_band") as isolate,
            self.assertRaises(ocr_worker.OCRPreviewCancelled),
        ):
            ocr_worker.recognize_dialogue_band(self.image, cancelled=cancelled.is_set)
        isolate.assert_not_called()
        self.assertIsNone(self.owner.pid)

    def test_shutdown_during_band_extraction_preserves_request_cancellation(self):
        self.owner.configure_sparse_model("prepared-model")
        cancelled = Event()

        def shutdown(image):
            cancelled.set()
            self.owner.close()
            return image

        with (
            patch.object(ocr_worker, "_shared_service", return_value=self.owner),
            patch("vntts.ocr.sparse.isolate_dialogue_band", side_effect=shutdown),
            self.assertRaises(ocr_worker.OCRPreviewCancelled),
        ):
            ocr_worker.recognize_dialogue_band(self.image, cancelled=cancelled.is_set)
        self.assertTrue(cancelled.is_set())
        self.assertIsNone(self.owner.pid)

    def test_native_warmup_and_recognition_share_the_child_process(self):
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            self.assertEqual(self.owner.probe("eng", None), "test")
            pid = self.owner.pid
            self.assertEqual(self.recognize().text, "Hello world")
            self.assertEqual(self.owner.pid, pid)

    def test_cancelled_native_warmup_releases_the_child_process(self):
        self.assert_inference_cancelled(
            lambda: self.owner.probe("eng", None), hanging_worker
        )

    def test_sparse_rgb_route_reuses_worker_and_retains_uncertain_result(self):
        self.sparse_image()
        self.owner.configure_sparse_model("prepared-model")
        with patch.object(ocr_worker, "_worker_main", sparse_worker):
            self.assertIsNone(self.owner.pid)
            result = self.recognize()
            pid = self.owner.pid
            repeated = self.recognize()
        self.assertEqual(result.text, "I ...")
        self.assertEqual(result.confidence, 42)
        self.assertFalse(result.is_readable())
        self.assertEqual(result.profile, "ppocrv5-sparse")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(repeated, result)
        self.assertEqual(self.owner.pid, pid)

    def test_missing_sparse_model_is_diagnosed_only_on_explicit_request(self):
        self.sparse_image()
        with patch.object(ocr_worker, "_worker_main", sparse_worker):
            with patch("vntts.ocr.sparse.isolate_sparse_line") as isolate:
                result = self.recognize()
                isolate.assert_not_called()
            self.assertFalse(result.sparse_model_needed)
            pid = self.owner.pid
            diagnostic = self.recognize(diagnose_missing_sparse_model=True)
        self.assertTrue(diagnostic.sparse_model_needed)
        self.assertEqual(diagnostic.text, "")
        self.assertEqual(diagnostic.attempts, 1)
        self.assertFalse(diagnostic.is_readable())
        self.assertEqual(self.owner.pid, pid)

    def test_timeout_during_sparse_inference_reaps_worker(self):
        self.sparse_image()
        self.owner.configure_sparse_model("hang")
        with patch.object(ocr_worker, "_worker_main", sparse_worker):
            with self.assertRaises(TimeoutError):
                self.recognize(timeout=1)
        self.assertIsNone(self.owner.pid)

    def test_cancellation_during_sparse_inference_reaps_worker(self):
        self.sparse_image()
        self.owner.configure_sparse_model("hang")
        self.assert_inference_cancelled(self.recognize, sparse_worker, sparse=True)

    def assert_inference_cancelled(self, recognize, worker, *, sparse=False):
        errors = []

        def read():
            try:
                recognize()
            except Exception as error:
                errors.append(error)

        with patch.object(ocr_worker, "_worker_main", worker):
            reader = Thread(target=read)
            reader.start()
            try:
                deadline = monotonic() + 3
                while monotonic() < deadline:
                    directory = self.owner._directory
                    request = (
                        Path(directory.name) / "request.json" if directory else None
                    )
                    if request and request.exists():
                        try:
                            if not sparse or json.loads(request.read_text()).get(
                                "sparse"
                            ):
                                break
                        except json.JSONDecodeError:
                            pass
                    sleep(0.01)
                else:
                    self.fail("OCR inference did not start")
                self.owner.cancel_pending()
            finally:
                self.owner.cancel_pending()
                reader.join(4)
        self.assertFalse(reader.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], ocr_worker.OCRPreviewCancelled)
        self.assertIsNone(self.owner.pid)

    def test_reuses_pid_and_preserves_parent_registry_pipeline(self):
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            first = self.recognize()
            pid = self.owner.pid
            second = self.recognize(language="eng+rus")
        self.assertEqual(first.text, "Hello world")
        self.assertEqual(second.text, first.text)
        self.assertEqual(self.owner.pid, pid)
        self.assertTrue(self.owner._process.is_alive())

    def test_direct_ocr_preserves_partial_recognizers(self):
        text = Mock(return_value="Custom dialogue")
        data = Mock(return_value={"text": ["Custom"], "conf": [87]})
        with (
            patch.object(ocr_worker, "_service", self.owner),
            patch.object(ocr_worker, "_accepting", True),
            patch.object(ocr_worker, "_worker_main", successful_worker),
        ):
            custom_text = recognize_dialog_image_result(
                self.image, recognize_text=text, ocr_regions=self.regions
            )
            custom_data = recognize_dialog_image_result(
                self.image, recognize_data=data, ocr_regions=self.regions
            )
        self.assertEqual(
            (custom_text.text, custom_text.confidence), ("Custom dialogue", 95)
        )
        self.assertEqual(
            (custom_data.text, custom_data.confidence), ("Hello world", 87)
        )

    def test_timeout_kills_worker_and_next_request_recovers(self):
        with patch.object(ocr_worker, "_worker_main", hanging_worker):
            with self.assertRaises(TimeoutError):
                self.recognize(timeout=1)
        self.assertIsNone(self.owner.pid)
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            self.assertEqual(self.recognize().text, "Hello world")

    def test_crash_and_partial_result_do_not_hang_or_return_stale_text(self):
        for worker in (crashing_worker, partial_result_worker):
            with self.subTest(worker=worker.__name__):
                with patch.object(ocr_worker, "_worker_main", worker):
                    started = monotonic()
                    with self.assertRaises((EOFError, RuntimeError)):
                        self.recognize(timeout=3)
                    self.assertLess(monotonic() - started, 4)
                    self.assertIsNone(self.owner.pid)

    def test_cancellation_interrupts_active_and_queued_requests(self):
        errors = []

        def read():
            try:
                self.recognize()
            except Exception as error:
                errors.append(error)

        with patch.object(ocr_worker, "_worker_main", hanging_worker):
            threads = [Thread(target=read) for _ in range(2)]
            for thread in threads:
                thread.start()
            try:
                deadline = monotonic() + 3
                while self.owner.pid is None and monotonic() < deadline:
                    sleep(0.01)
                self.owner.cancel_pending()
            finally:
                for thread in threads:
                    thread.join(4)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(len(errors), 2)
            self.assertTrue(all("cancelled" in str(error) for error in errors))
            self.assertIsNone(self.owner.pid)

    def test_precancelled_request_never_starts_worker(self):
        cancelled = Event()
        cancelled.set()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.recognize(cancelled=cancelled.is_set)
        self.assertIsNone(self.owner.pid)

    def test_close_reaps_idle_worker_and_rejects_later_use(self):
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            self.recognize()
        process = self.owner._process
        self.owner.close()
        self.assertTrue(process._closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.recognize()

    def test_executable_or_tessdata_change_replaces_process(self):
        with patch.object(ocr_worker, "_worker_main", successful_worker):
            self.recognize()
            pid = self.owner.pid
            with patch.dict(os.environ, {"TESSDATA_PREFIX": "/different-models"}):
                self.recognize()
                self.assertNotEqual(pid, self.owner.pid)

    def test_invalid_budget_fails_before_startup(self):
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.recognize(timeout=timeout)
        self.assertIsNone(self.owner.pid)

    def test_shutdown_seals_admission_until_explicit_startup(self):
        with (
            patch.object(ocr_worker, "_service", self.owner),
            patch.object(ocr_worker, "_accepting", True),
        ):
            ocr_worker.close_ocr_worker()
            with self.assertRaises(ocr_worker.OCRPreviewCancelled):
                ocr_worker.recognize_native_dialogue(
                    self.image, "eng", cancelled=lambda: True
                )
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                ocr_worker.recognize_dialog_image_result(self.image)
            self.assertIs(ocr_worker._service, self.owner)
            ocr_worker.open_ocr_worker()
            self.assertIsNone(ocr_worker._service)
            self.assertTrue(ocr_worker._accepting)

    def test_model_configuration_does_not_reopen_closed_ocr_admission(self):
        with (
            patch.object(ocr_worker, "_service", None),
            patch.object(ocr_worker, "_accepting", False),
            patch.object(ocr_worker, "_sparse_model_path", None),
        ):
            ocr_worker.configure_sparse_ocr("prepared-model")
            self.assertIsNone(ocr_worker._service)
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                ocr_worker.recognize_dialog_image_result(self.image)
            ocr_worker.open_ocr_worker()
            with patch.object(
                ocr_worker, "PersistentOCR", return_value=self.owner
            ) as owner:
                with patch.object(ocr_worker, "_worker_main", successful_worker):
                    ocr_worker.recognize_dialog_image_result(
                        self.image, ocr_regions=self.regions
                    )
            owner.assert_called_once_with("prepared-model")

    def test_runtime_start_serializes_ocr_admission_with_shutdown(self):
        from types import SimpleNamespace

        from vntts.controller_components import RuntimeLifecycleComponent
        from vntts.reading.ocr_runtime import ReadingOCR

        controller = SimpleNamespace(shutdown_requested=Event(), is_ready=True)
        controller.ocr = ReadingOCR(controller)
        lifecycle = RuntimeLifecycleComponent(controller)

        def opened():
            acquired = lifecycle._shutdown_lock.acquire(blocking=False)
            if acquired:
                lifecycle._shutdown_lock.release()
            self.assertFalse(acquired, "OCR admission must share the shutdown lock")

        with patch(
            "vntts.reading.ocr_runtime.open_ocr_worker", side_effect=opened
        ) as open_owner:
            self.assertTrue(lifecycle.start())
            open_owner.assert_called_once()
            controller.shutdown_requested.set()
            self.assertFalse(lifecycle.start())
            open_owner.assert_called_once()


if __name__ == "__main__":
    unittest.main()
