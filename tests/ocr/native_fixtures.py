import os
import unittest

from pytesseract import pytesseract as runtime

from vntts.ocr.tesseract_native import _library_candidates

requires_native_tesseract = unittest.skipUnless(
    os.environ.get("VNTTS_TESSERACT_LIBRARY")
    or _library_candidates(str(runtime.tesseract_cmd)),
    "Native Tesseract library is not installed",
)
