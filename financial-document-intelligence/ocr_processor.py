import pymupdf
from PIL import Image


class OCRProcessor:

    def page_to_image(self, page: pymupdf.Page) -> Image.Image:
        pix = page.get_pixmap(
            dpi=300,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples
        )

        return image