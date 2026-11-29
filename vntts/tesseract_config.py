"""Shared Tesseract settings for native OCR requests."""

SAUVOLA_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("thresholding_method", "2"),
    ("thresholding_window_size", "0.33"),
    ("thresholding_kfactor", "0.5"),
)


def tesseract_config(psm: int) -> str:
    return f"--psm {psm}" + "".join(
        f" -c {name}={value}" for name, value in SAUVOLA_PARAMETERS
    )
