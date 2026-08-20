"""Tests for the four chunking strategies."""

import numpy as np
import pytest

from ingestion.chunking import (
    ChunkableDocument,
    FixedSizeChunker,
    HierarchicalChunker,
    RecursiveChunker,
    SemanticChunker,
    get_chunker,
)
from models import Document, Element, SourceType


def make_doc(text: str) -> ChunkableDocument:
    return ChunkableDocument(
        document=Document(
            id="doc_test",
            source_path="test.txt",
            source_type=SourceType.CHAT,
            title="Test doc",
        ),
        elements=[Element(kind="paragraph", text=text)],
    )


def test_fixed_size_chunker():
    chunker = FixedSizeChunker(size=10, overlap=2)
    doc = make_doc("word " * 25)
    chunks = chunker.chunk(doc)
    assert len(chunks) == 3
    assert all(len(c.text.split()) == 10 for c in chunks[:-1])
    assert len(chunks[-1].text.split()) <= 10
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())


def test_fixed_size_chunker_validates_overlap():
    with pytest.raises(ValueError):
        FixedSizeChunker(size=5, overlap=5)


def test_recursive_chunker_keeps_headings():
    chunker = RecursiveChunker(size=100, overlap=10)
    doc = ChunkableDocument(
        document=make_doc("").document,
        elements=[
            Element(kind="heading", text="Revenue", level=1),
            Element(kind="paragraph", text="Revenue grew 12% this quarter."),
            Element(kind="heading", text="Costs", level=1),
            Element(kind="paragraph", text="Costs fell by 4%."),
        ],
    )
    chunks = chunker.chunk(doc)
    assert chunks
    revenue = next(c for c in chunks if "12%" in c.text)
    assert "Revenue" in revenue.headings
    assert all(c.chunker == "recursive" for c in chunks)


def test_semantic_chunker_breaks_on_similarity_dip():
    sentences = (
        ["The cat sat on the mat.", "A cat likes naps.", "Cats hunt mice."]
        + [
            "Quantum computers use qubits.",
            "Qubits superpose and entangle.",
            "Quantum error correction is hard.",
        ]
    )
    keyword = {0: "cat", 1: "cat", 2: "cat", 3: "qubit", 4: "qubit", 5: "qubit"}

    def embed(texts):
        out = []
        for t in texts:
            vec = np.zeros(16)
            topic = "cat" if "cat" in t else "qubit"
            vec[0:8] = 1.0 if topic == "cat" else -1.0
            out.append(vec)
        return [v.tolist() for v in out]

    chunker = SemanticChunker(threshold=0.2, min_size=1, max_size=10, embed_fn=embed)
    doc = make_doc(" ".join(sentences))
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 2
    assert "cat" in chunks[0].text
    assert "qubit" in chunks[-1].text


def test_semantic_chunker_requires_embedder_if_needed():
    chunker = SemanticChunker(embed_fn=lambda texts: [[0.0] * 4] * len(texts))
    doc = make_doc("One sentence. Another sentence. Third one.")
    chunks = chunker.chunk(doc)
    assert chunks


def test_hierarchical_chunker_links_parents():
    doc = make_doc("one " * 30 + "\ntwo " * 30)
    chunker = HierarchicalChunker(child_size=20, parent_size=60)
    chunks = chunker.chunk(doc)
    children = [c for c in chunks if not c.metadata.get("is_parent")]
    parents = [c for c in chunks if c.metadata.get("is_parent")]
    assert children and parents
    assert all(c.parent_id for c in children)
    parent_ids = {p.id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    assert all(p.chunker == "hierarchical" for p in parents)


def test_get_chunker_registry():
    assert isinstance(get_chunker("fixed", size=10, overlap=2), FixedSizeChunker)
    with pytest.raises(ValueError, match="Unknown chunker"):
        get_chunker("nope")