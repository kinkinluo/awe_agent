from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from awepep.agent.links import extract_urls


@dataclass(frozen=True)
class PdfExtractResult:
    text: str
    num_pages: int
    backend: str
    low_text: bool


def extract_pdf_urls(pdf_path: Path, *, max_pages: int | None = None) -> list[str]:
    if not pdf_path.exists():
        raise FileNotFoundError(str(pdf_path))

    urls: list[str] = []

    # Prefer pypdf because it can read link annotations quickly.
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        pages = reader.pages[:max_pages] if max_pages else reader.pages
        for page in pages:
            annots = page.get("/Annots") or []
            for a in annots:
                try:
                    annot = a.get_object()
                except Exception:  # noqa: BLE001
                    continue
                action = annot.get("/A") if isinstance(annot, dict) else None
                if not isinstance(action, dict):
                    continue
                uri = action.get("/URI")
                if isinstance(uri, bytes):
                    try:
                        uri = uri.decode("utf-8", errors="ignore")
                    except Exception:  # noqa: BLE001
                        uri = None
                if isinstance(uri, str) and uri.lower().startswith("http"):
                    if uri not in urls:
                        urls.append(uri)

            # Also scan extracted text for plain URLs.
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                text = ""
            for u in extract_urls(text):
                if u not in urls:
                    urls.append(u)

        return urls
    except ModuleNotFoundError:
        pass

    # Fallback: pdfplumber text scan only.
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(str(pdf_path)) as pdf:
            pages = pdf.pages[:max_pages] if max_pages else pdf.pages
            for page in pages:
                for u in extract_urls(page.extract_text() or ""):
                    if u not in urls:
                        urls.append(u)
        return urls
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "PDF URL extraction requires `pypdf` or `pdfplumber`. "
            "Install agent extras: `pip install -e .[agent]`."
        ) from e


def extract_pdf_text(
    pdf_path: Path,
    *,
    max_pages: int = 2,
    low_text_threshold: int = 200,
) -> PdfExtractResult:
    if not pdf_path.exists():
        raise FileNotFoundError(str(pdf_path))

    try:
        import pdfplumber  # type: ignore

        texts: list[str] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            num_pages = len(pdf.pages)
            for page in pdf.pages[: max_pages]:
                texts.append(page.extract_text() or "")
        text = "\n".join(t for t in texts if t)
        low_text = len(text.strip()) < low_text_threshold
        return PdfExtractResult(text=text, num_pages=num_pages, backend="pdfplumber", low_text=low_text)
    except ModuleNotFoundError:
        pass

    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)
        texts = []
        for i in range(min(max_pages, num_pages)):
            texts.append(reader.pages[i].extract_text() or "")
        text = "\n".join(t for t in texts if t)
        low_text = len(text.strip()) < low_text_threshold
        return PdfExtractResult(text=text, num_pages=num_pages, backend="pypdf", low_text=low_text)
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "PDF extraction requires `pdfplumber` or `pypdf`. "
            "Install agent extras: `pip install -e .[agent]`."
        ) from e
