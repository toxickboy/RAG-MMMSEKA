"""Markdown parser preserving headings, paragraphs, lists, tables, and code."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from models import Document, Element, SourceType
from .base import Parser, register_parser

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+)$")


def _make_document(path: Path) -> Document:
    return Document(
        id=f"doc_{uuid4().hex[:12]}",
        source_path=str(path),
        source_type=SourceType.MARKDOWN,
        title=path.stem,
    )


@register_parser("markdown")
class MarkdownParser(Parser):
    """Parses common Markdown structure into ordered document elements."""

    def parse(self, path: Path) -> tuple[Document, list[Element]]:
        doc = _make_document(path)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        elements: list[Element] = []
        paragraph: list[str] = []
        list_items: list[str] = []
        table_rows: list[str] = []
        code_lines: list[str] = []
        in_code = False

        def flush_paragraph() -> None:
            if paragraph:
                elements.append(Element(kind="paragraph", text=" ".join(paragraph)))
                paragraph.clear()

        def flush_list() -> None:
            if list_items:
                elements.append(
                    Element(kind="list", text="\n".join(f"- {item}" for item in list_items))
                )
                list_items.clear()

        def flush_table() -> None:
            if table_rows:
                elements.append(Element(kind="table", text="\n".join(table_rows)))
                table_rows.clear()

        def flush_code() -> None:
            if code_lines:
                elements.append(Element(kind="paragraph", text="\n".join(code_lines)))
                code_lines.clear()

        for raw_line in lines:
            line = raw_line.rstrip()
            stripped = line.strip()

            if stripped.startswith("```") or stripped.startswith("~~~"):
                flush_paragraph()
                flush_list()
                flush_table()
                if in_code:
                    flush_code()
                in_code = not in_code
                continue

            if in_code:
                if stripped:
                    code_lines.append(line)
                continue

            if not stripped:
                flush_paragraph()
                flush_list()
                flush_table()
                continue

            heading = _HEADING_RE.match(stripped)
            if heading:
                flush_paragraph()
                flush_list()
                flush_table()
                elements.append(
                    Element(
                        kind="heading",
                        text=heading.group(2).strip(),
                        level=len(heading.group(1)),
                    )
                )
                continue

            list_match = _LIST_RE.match(line)
            if list_match:
                flush_paragraph()
                flush_table()
                list_items.append(list_match.group(1).strip())
                continue

            if self._is_table_row(stripped):
                flush_paragraph()
                flush_list()
                if not self._is_table_separator(stripped):
                    table_rows.append(" | ".join(cell.strip() for cell in stripped.strip("|").split("|")))
                continue

            flush_list()
            flush_table()
            paragraph.append(stripped)

        flush_paragraph()
        flush_list()
        flush_table()
        flush_code()
        return doc, elements

    @staticmethod
    def _is_table_row(line: str) -> bool:
        return line.count("|") >= 2

    @staticmethod
    def _is_table_separator(line: str) -> bool:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)
