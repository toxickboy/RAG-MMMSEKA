"""Layout-aware PDF parser built on PyMuPDF.

Preserves document structure: headings (font-size based), tables (detected
geometrically and serialized row-by-row), and figures with captions instead of
the naive text-soup produced by plain text extraction.
"""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import fitz  # PyMuPDF

from models import Document, Element, SourceType
from .base import Parser, register_parser

_HEADING_SIZE_RATIO = 1.15
_CAPTION_RE = re.compile(r"^\s*(figure|fig\.?|table)\s*\d+[:\-.]", re.IGNORECASE)


def _make_document(path: Path) -> Document:
    return Document(
        id=f"doc_{uuid4().hex[:12]}",
        source_path=str(path),
        source_type=SourceType.PDF,
        title=path.stem,
    )


@register_parser("pdf")
class PdfParser(Parser):
    """Structure-preserving PDF parser using PyMuPDF layout analysis."""

    def parse(self, path: Path) -> tuple[Document, list[Element]]:
        doc = _make_document(path)
        elements: list[Element] = []
        with fitz.open(path) as pdf:
            pages = [page.get_text("dict") for page in pdf]
            body_size = self._estimate_body_size(pages)

            for page_idx, (pdf_page, page_dict) in enumerate(zip(pdf, pages)):
                page_number = page_idx + 1
                page_rect = pdf_page.rect
                tables = list(pdf_page.find_tables())
                table_bboxes = [t.bbox for t in tables]
                text_blocks = self._text_blocks(page_dict)
                image_blocks = self._image_blocks(page_dict)

                for block in text_blocks:
                    if self._overlaps_any(block, table_bboxes):
                        continue
                    text, max_size = block["text"], block["max_size"]
                    if self._is_noise(text):
                        continue
                    is_heading = max_size >= body_size * _HEADING_SIZE_RATIO or (
                        self._is_caption(text) and max_size >= body_size * 0.95
                    )
                    elements.append(
                        Element(
                            kind="heading" if is_heading else "paragraph",
                            text=text,
                            level=1 if is_heading else None,
                            page=page_number,
                        )
                    )

                for table in tables:
                    elements.append(self._table_element(table, page_number))

                for image_block in image_blocks:
                    caption = self._caption_near(text_blocks, image_block)
                    label = caption or image_block.get("alt") or "untitled figure"
                    elements.append(
                        Element(
                            kind="figure",
                            text=f"[Figure: {label}]",
                            page=page_number,
                            metadata={
                                "image_rect": list(image_block["bbox"]),
                                "caption": caption,
                            },
                        )
                    )
        return doc, elements

    @staticmethod
    def _estimate_body_size(pages: list[dict]) -> float:
        sizes = [
            block["max_size"]
            for page in pages
            for block in PdfParser._text_blocks(page)
            if block["max_size"] > 1.0
        ]
        return sorted(sizes)[len(sizes) // 2] if sizes else 11.0

    @staticmethod
    def _text_blocks(page_dict: dict) -> list[dict]:
        blocks: list[dict] = []
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            x0, y0, x1, y1 = block["bbox"]
            text_parts: list[str] = []
            sizes: list[float] = []
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text_parts.append(span.get("text", ""))
                    sizes.append(span.get("size", 0.0))
            text = " ".join("".join(text_parts).split())
            if not text:
                continue
            blocks.append(
                {
                    "bbox": (x0, y0, x1, y1),
                    "text": text,
                    "max_size": max(sizes) if sizes else 0.0,
                }
            )
        return blocks

    @staticmethod
    def _image_blocks(page_dict: dict) -> list[dict]:
        return [
            {"bbox": tuple(block["bbox"]), "alt": ""}
            for block in page_dict.get("blocks", [])
            if block.get("type") == 1
        ]

    @staticmethod
    def _caption_near(text_blocks: list[dict], image_block: dict) -> str:
        ix0, iy0, ix1, iy1 = image_block["bbox"]
        for block in text_blocks:
            bx0, by0, bx1, by1 = block["bbox"]
            if not PdfParser._is_caption(block["text"]):
                continue
            below = by0 >= iy1 - 2 and by0 <= iy1 + 60
            above = by1 <= iy0 + 2 and by1 >= iy0 - 20
            aligned = abs(bx0 - ix0) < 100
            if (below or above) and aligned:
                return block["text"]
        return ""

    @staticmethod
    def _table_element(table, page_number: int) -> Element:
        rows = table.extract()
        text = "\n".join(
            " | ".join((cell.strip() if cell else "") for cell in row)
            for row in rows
        )
        return Element(
            kind="table",
            text=text,
            page=page_number,
            metadata={"table_bbox": list(table.bbox)},
        )

    @staticmethod
    def _is_caption(text: str) -> bool:
        return bool(_CAPTION_RE.match(text))

    @staticmethod
    def _is_noise(text: str) -> bool:
        s = text.strip()
        if not s:
            return True
        if re.fullmatch(r"[\d\-–_.\s()/]*", s):  # page numbers, ticks
            return True
        return len(s) < 3

    @staticmethod
    def _overlaps_any(block: dict, bboxes: list) -> bool:
        x0, y0, x1, y1 = block["bbox"]
        for bx0, by0, bx1, by1 in bboxes:
            if not (x1 <= bx0 or x0 >= bx1 or y1 <= by0 or y0 >= by1):
                return True
        return False