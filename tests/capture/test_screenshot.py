"""Exercise RGB crops with synthetic native frame bytes."""

import unittest
from unittest.mock import patch

from PIL import Image

from tests.capture.native_fixtures import native_frame
from vntts.capture.screenshot import capture_dialog
from vntts.capture.targets import DisplayCaptureTarget
from vntts.ocr.regions import DialogRegion


class CaptureScreenshotTest(unittest.TestCase):
    def test_dialog_crop_at_frame_edge_preserves_pixels_and_handler_ownership(self):
        source = Image.new("RGBA", (4, 3))
        source.putdata(
            [(x * 40, y * 40, 90, x + y) for y in range(3) for x in range(4)]
        )
        frame = native_frame(
            source, content_rect=(1, 1, 3, 2), window_id=None, pid=None
        )
        region = DialogRegion(1 / 3, 0, 2 / 3, 1)
        canonical_images = []
        marker = (255, 0, 0)

        def modify_canonical(image: Image.Image) -> None:
            canonical_images.append(image)
            image.putpixel((1, 1), marker)

        with patch.object(DisplayCaptureTarget, "capture_native", return_value=frame):
            dialog, _ = capture_dialog(region=region, save_screenshot=False)
            modified, _ = capture_dialog(
                region=region, save_screenshot=False, canonical_handler=modify_canonical
            )

        expected = source.convert("RGB").crop((2, 1, 4, 3))
        self.assertEqual(dialog.mode, "RGB")
        self.assertEqual(dialog.size, expected.size)
        self.assertEqual(dialog.tobytes(), expected.tobytes())
        self.assertEqual(modified.getpixel((0, 1)), marker)
        canonical_images[0].putpixel((1, 1), (0, 0, 0))
        self.assertEqual(modified.getpixel((0, 1)), marker)
        self.assertEqual(frame.to_image().getpixel((2, 2)), expected.getpixel((0, 1)))
