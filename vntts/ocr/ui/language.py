"""Named OCR languages with support for custom Tesseract language lists."""

from PySide6.QtWidgets import QComboBox

LANGUAGE_NAMES = {
    "eng": "English",
    "jpn": "Japanese",
    "rus": "Russian",
    "deu": "German",
    "fra": "French",
    "spa": "Spanish",
    "kor": "Korean",
    "chi_sim": "Simplified Chinese",
    "chi_tra": "Traditional Chinese",
}


class OcrLanguagePicker(QComboBox):
    def __init__(self, code: str) -> None:
        super().__init__()
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setAccessibleName("Text language")
        self.setToolTip(
            "Choose the language shown in the game or enter a custom OCR code."
        )
        for language, name in LANGUAGE_NAMES.items():
            self.addItem(name, language)
        self.set_code(code)

    def set_code(self, code: str) -> None:
        self.setCurrentIndex(self.findData(code))
        if self.currentIndex() < 0:
            self.setEditText(code)

    def code(self) -> str:
        value = self.currentText().strip()
        for code, name in LANGUAGE_NAMES.items():
            if name.casefold() == value.casefold():
                return code
        return value
