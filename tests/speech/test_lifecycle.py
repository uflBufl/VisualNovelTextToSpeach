import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from vntts.speech.lifecycle import shutdown_speech_backend


class BackendLifecycleTest(unittest.TestCase):
    def test_shutdown_preserves_failure_identity_and_fallback_contract(self):
        for method in ("shutdown", "stop"):
            for primary in (None, ValueError("render failed"), KeyboardInterrupt()):
                for failure in (RuntimeError("cleanup failed"), SystemExit(3)):
                    with self.subTest(method=method, primary=primary, failure=failure):
                        cleanup = Mock(side_effect=failure)
                        backend = SimpleNamespace(**{method: cleanup})
                        if primary is None:
                            with self.assertRaises(type(failure)) as raised:
                                shutdown_speech_backend(backend)
                            self.assertIs(raised.exception, failure)
                        else:
                            shutdown_speech_backend(backend, primary_error=primary)
                            self.assertIn(
                                f"Speech backend shutdown failed: {failure}",
                                primary.__notes__,
                            )
                        cleanup.assert_called_once_with()

    def test_shutdown_prefers_release_to_interrupt_and_accepts_no_backend(self):
        backend = SimpleNamespace(shutdown=Mock(), stop=Mock())
        shutdown_speech_backend(backend)
        backend.shutdown.assert_called_once_with()
        backend.stop.assert_not_called()
        shutdown_speech_backend(None)
