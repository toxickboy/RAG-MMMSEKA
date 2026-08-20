"""Chat export parser (WhatsApp-style timestamped transcripts, JSONL)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import uuid4

from models import Document, Element, SourceType
from .base import Parser, register_parser

_MESSAGE_RE = re.compile(
    r"^\[(\d{1,2}[/.]\d{1,2}[/.]\d{2,4}),\s*\d{1,2}:\d{2}(?::\d{2})?"
    r"(?:\s?[APap][Mm])?\]\s+([^:]+):\s*(.*)$"
)
_SYSTEM_RE = re.compile(
    r"^\s*(?:Messages and calls|This chat|You can now call|To send contact)",
    re.IGNORECASE,
)
_JSON_KEYS = {"role", "message", "sender", "text", "content"}


def _make_document(path: Path) -> Document:
    return Document(
        id=f"doc_{uuid4().hex[:12]}",
        source_path=str(path),
        source_type=SourceType.CHAT,
        title=path.stem,
    )


@register_parser("chat")
class ChatParser(Parser):
    """Parses WhatsApp-style text exports and JSONL chat transcripts."""

    def parse(self, path: Path) -> tuple[Document, list[Element]]:
        doc = _make_document(path)
        if path.suffix.lower() == ".jsonl":
            return doc, self._parse_jsonl(path)
        return doc, self._parse_whatsapp(path)

    @staticmethod
    def _parse_whatsapp(path: Path) -> list[Element]:
        elements: list[Element] = []
        current: dict[str, str] | None = None

        def flush() -> None:
            nonlocal current
            if current:
                elements.append(
                    Element(
                        kind="paragraph",
                        text=f"{current['sender']}: {current['text']}",
                        metadata={"sender": current["sender"]},
                    )
                )
            current = None

        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            if _SYSTEM_RE.match(line):
                continue
            match = _MESSAGE_RE.match(line.strip())
            if match:
                flush()
                current = {"sender": match.group(2), "text": match.group(3)}
            elif current is not None:
                current["text"] += "\n" + line.strip()
        flush()
        return elements

    @staticmethod
    def _parse_jsonl(path: Path) -> list[Element]:
        elements: list[Element] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or not _JSON_KEYS.intersection(record):
                continue
            text = str(record.get("text") or record.get("content") or record.get("message") or "")
            sender = str(record.get("role") or record.get("sender") or "user")
            if text:
                elements.append(
                    Element(
                        kind="paragraph",
                        text=f"{sender}: {text}",
                        metadata={"sender": sender},
                    )
                )
        return elements
