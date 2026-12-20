"""Synthetic Reverse: 1999 pages for OCR and preview tests."""

from PIL import Image, ImageDraw


def sheet() -> Image.Image:
    image = Image.new("RGB", (1000, 750), "#181818")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 999, 25), fill="white")
    draw.rectangle((20, 165, 303, 610), fill="#cfb898")
    draw.text((70, 300), "Date and place", fill="black", font_size=16)
    draw.rectangle((325, 180, 958, 599), fill="#ebe9e6")
    draw.line((333, 400, 360, 400), fill="#999999", width=4)
    draw.rectangle((949, 232, 951, 584), fill="#777777")
    draw.polygon(((912, 585), (924, 585), (918, 596)), fill="black")
    return image


def dialogue(color: str) -> Image.Image:
    image = sheet()
    draw = ImageDraw.Draw(image)
    draw.text((352, 224), "Previous entry.", fill="black", font_size=15)
    draw.ellipse((450, 251, 810, 468), fill="#555555")
    draw.rectangle((352, 506, 428, 526), fill=color)
    draw.text((357, 507), "Ada", fill="black", font_size=15)
    draw.text((352, 536), "A new line that wraps", fill="black", font_size=15)
    draw.text((352, 553), "onto the next row.", fill="black", font_size=15)
    return image
