"""HTML parser preserving headings, paragraphs, lists, tables, and figures."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from bs4 import BeautifulSoup, Tag

from models import Document, Element, SourceType
from .base import Parser, register_parser

_SKIP_TAGS = {"script", "style", "nav", "footer", "header", "noscript", "form"}


def _make_document(path: Path) -> Document:
    return Document(
        id=f"doc_{uuid4().hex[:12]}",
        source_path=str(path),
        source_type=SourceType.HTML,
        title=path.stem,
    )


@register_parser("html")
class HtmlParser(Parser):
    """Structure-preserving HTML parser built on BeautifulSoup."""

    def parse(self, path: Path) -> tuple[Document, list[Element]]:
        doc = _make_document(path)
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
        for tag in soup.find_all(_SKIP_TAGS):
            tag.decompose()
        elements: list[Element] = []
        for node in soup.body.children if soup.body else soup.children:
            self._walk(node, elements)
        return doc, elements

    def _walk(self, node, elements: list[Element]) -> None:
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name in _SKIP_TAGS:
            return
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            text = self._text(node)
            if text:
                elements.append(Element(kind="heading", text=text, level=int(name[1])))
            return
        if name == "p":
            text = self._text(node)
            if text:
                elements.append(Element(kind="paragraph", text=text))
            return
        if name in {"ul", "ol"}:
            items = [self._text(li) for li in node.find_all("li", recursive=False)]
            items = [it for it in items if it]
            if items:
                elements.append(
                    Element(kind="list", text="\n".join(f"- {it}" for it in items))
                )
            return
        if name == "table":
            elements.append(self._table_element(node))
            return
        if name in {"img", "figure"}:
            self._figure_element(node, elements)
            return
        if name in {"pre", "code"}:
            text = node.get_text().strip()
            if text:
                elements.append(Element(kind="paragraph", text=text))
            return
        for child in node.children:
            self._walk(child, elements)

    @staticmethod
    def _text(node: Tag) -> str:
        return " ".join(node.get_text().split())

    @classmethod
    def _table_element(cls, node: Tag) -> Element:
        rows = []
        for tr in node.find_all("tr"):
            cells = [cls._text(c) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(" | ".join(cells))
        return Element(kind="table", text="\n".join(rows))

    def _figure_element(self, node: Tag, elements: list[Element]) -> None:
        fig = node if node.name == "figure" else node.find_parent("figure")
        if fig is not None:
            caption_tag = fig.find("figcaption")
            caption = self._text(caption_tag) if caption_tag else ""
            alt = ""
            img = fig.find("img")
            if img is not None and img.get("alt"):
                alt = img["alt"]
            label = caption or alt or "untitled figure"
            elements.append(
                Element(
                    kind="figure",
                    text=f"[Figure: {label}]",
                    metadata={"caption": caption, "alt": alt},
                )
            )
            return
        alt = node.get("alt", "")
        if alt:
            elements.append(
                Element(kind="figure", text=f"[Figure: {alt}]", metadata={"alt": alt})
            )
