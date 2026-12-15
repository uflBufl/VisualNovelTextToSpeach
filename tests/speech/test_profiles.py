import unittest

from vntts.speech.errors import TTSConfigurationError
from vntts.speech.profiles import validate_speed, validate_volume


class SpeechProfileTest(unittest.TestCase):
    def test_speech_settings_share_validation(self):
        self.assertEqual(validate_volume(0.5), 0.5)
        self.assertEqual(validate_speed(1), 1.0)
        with self.assertRaisesRegex(TTSConfigurationError, "between 0 and 1"):
            validate_volume(2)
        with self.assertRaisesRegex(TTSConfigurationError, "number"):
            validate_speed(False)
