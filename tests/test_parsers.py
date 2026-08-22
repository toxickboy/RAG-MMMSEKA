"""Tests for structure-preserving parsers."""

import pytest

from ingestion.parsers import parse_file


def test_html_parser_preserves_structure(tmp_path):
    html = tmp_path / "page.html"
    html.write_text(
        """
        <html><body>
          <h1>Quarterly Report</h1>
          <h2>Revenue</h2>
          <p>Revenue grew 12% this quarter.</p>
          <table>
            <tr><th>Region</th><th>Revenue</th></tr>
            <tr><td>EMEA</td><td>1.2M</td></tr>
          </table>
          <figure>
            <img src="chart.png" alt="Revenue chart"/>
            <figcaption>Figure 1: Revenue by region</figcaption>
          </figure>
          <ul><li>first</li><li>second</li></ul>
        </body></html>
        """
    )
    doc, elements = parse_file(html)
    kinds = [(e.kind, e.text) for e in elements]
    assert doc.source_type.value == "html"
    assert ("heading", "Quarterly Report") in kinds
    assert ("heading", "Revenue") in kinds
    assert any(kind == "table" and "Region" in text for kind, text in kinds)
    fig = next(e for e in elements if e.kind == "figure")
    assert "Revenue by region" in fig.text
    assert fig.metadata["alt"] == "Revenue chart"
    assert any(kind == "list" and "first" in text for kind, text in kinds)
    heading = next(e for e in elements if e.text == "Revenue")
    assert heading.level == 2


def test_chat_parser_whatsapp_format(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "[12/05/24, 3:04:22 PM] Alice: Hello team\n"
        "This is a continuation line.\n"
        "[12/05/24, 3:05:00 PM] Bob: Revenues are up.\n"
        "Messages and calls are end-to-end encrypted. Don't share sensitive info.\n"
    )
    doc, elements = parse_file(chat)
    assert doc.source_type.value == "chat"
    texts = [e.text for e in elements]
    assert any("Alice" in t and "continuation line" in t for t in texts)
    assert any("Bob" in t and "Revenues are up" in t for t in texts)
    assert not any("end-to-end encrypted" in t for t in texts)


def test_chat_parser_jsonl(tmp_path):
    chat = tmp_path / "chat.jsonl"
    chat.write_text(
        '{"role": "user", "text": "What is 2+2?"}\n'
        '{"content": "It is 4.", "sender": "assistant"}\n'
        '{"unrelated": "data"}\n'
    )
    doc, elements = parse_file(chat)
    texts = [e.text for e in elements]
    assert len(elements) == 2
    assert "user: What is 2+2?" in texts


def test_markdown_parser_preserves_structure(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text(
        """
# Product Notes

Intro paragraph spans
two lines.

## Pricing

- Basic plan is $9.
- Pro plan is $29.

| Plan | Price |
| --- | --- |
| Pro | $29 |

```python
print("hello")
```
        """,
        encoding="utf-8",
    )
    doc, elements = parse_file(md)
    kinds = [(e.kind, e.text) for e in elements]
    assert doc.source_type.value == "markdown"
    assert ("heading", "Product Notes") in kinds
    assert ("heading", "Pricing") in kinds
    assert any(kind == "paragraph" and "Intro paragraph spans two lines." in text for kind, text in kinds)
    assert any(kind == "list" and "Pro plan is $29." in text for kind, text in kinds)
    assert any(kind == "table" and "Plan | Price" in text for kind, text in kinds)
    assert any(kind == "paragraph" and 'print("hello")' in text for kind, text in kinds)


def test_unsupported_extension_raises(tmp_path):
    tmp = tmp_path / "data.docx"
    tmp.write_text("hi")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_file(tmp)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_file(tmp_path / "nope.pdf")


def test_pdf_parser_preserves_structure(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf = tmp_path / "report.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Annual Revenue Report", fontsize=18)
        page.insert_text((72, 110), "Revenue grew 12% this quarter.", fontsize=11)
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60))
        page.insert_image(fitz.Rect(72, 150, 172, 210), pixmap=pix)
        page.insert_text((72, 235), "Figure 1: Revenue by region.", fontsize=10)
        y = 260
        for line in ["Region | Revenue", "EMEA | 1.2M", "APAC | 2.1M"]:
            page.insert_text((72, y), line, fontsize=11)
            y += 16
        doc.save(pdf)

    doc, elements = parse_file(pdf)
    assert doc.source_type.value == "pdf"
    kinds = [(e.kind, e.text) for e in elements]
    assert any(kind == "heading" and "Annual Revenue Report" in text for kind, text in kinds)
    assert any(kind == "paragraph" and "12%" in text for kind, text in kinds)
    assert any(kind == "paragraph" and "Figure 1" in text for kind, text in kinds)
    assert any(kind == "figure" and "Revenue by region" in text for kind, text in kinds)
    assert any("Region" in text and "EMEA" in text for kind, text in kinds)
