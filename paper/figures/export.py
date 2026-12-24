"""Export the typeset architecture from the camera-ready page as a vector PDF and preview."""
from pathlib import Path
import fitz

base = Path(__file__).resolve().parent.parent
dest = base / "output/figures"
dest.mkdir(exist_ok=True, parents=True)
with fitz.open(base / "output/pdf/Folio_Preprint_v1.pdf") as doc, fitz.open() as single:
    page = next(p for p in doc if p.search_for("Two-block causal decoder"))
    y0 = page.search_for("Two-block causal decoder")[0].y0
    y1 = page.search_for("Figure 1.")[0].y0
    box = fitz.Rect(42, y0 - 6, 552, y1 - 3)
    target = single.new_page(width=box.width, height=box.height)
    target.show_pdf_page(target.rect, doc, page.number, clip=box)
    single.save(dest / "Folio-architecture.pdf", garbage=4, deflate=True)
    target.get_pixmap(matrix=fitz.Matrix(4, 4)).save(dest / "Folio-architecture.png")
