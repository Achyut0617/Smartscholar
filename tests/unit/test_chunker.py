import json

import pytest

from smartscholar.document_processing.chunker import Chunker

TEXT = " ".join(f"word{i}." for i in range(400))


@pytest.mark.parametrize("size,overlap", [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)])
def test_bad_sizes_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        Chunker(chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_gives_no_chunks(text):
    assert Chunker().chunk_text(text, "doc") == []


def test_chunks_respect_size_and_carry_metadata():
    chunks = Chunker(chunk_size=50, chunk_overlap=5).chunk_text(TEXT, "notes.pdf", source="uploads")
    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c["chunk_order"] == i
        assert c["chunk_id"] == f"notes.pdf_{i}"
        assert 0 < c["token_count"] <= 50
        assert c["character_count"] == len(c["text"])
        assert c["source"] == "uploads"
        assert len(c["chunk_hash"]) == 64


def test_same_text_gives_same_hashes():
    a = Chunker(50, 5).chunk_text(TEXT, "d")
    b = Chunker(50, 5).chunk_text(TEXT, "d")
    assert [c["chunk_hash"] for c in a] == [c["chunk_hash"] for c in b]


def test_save_to_json_round_trips(tmp_path):
    chunks = Chunker(50, 5).chunk_text("Résumé — naïve café. " * 20, "d")
    out = tmp_path / "chunks.json"
    Chunker().save_to_json(chunks, str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == chunks
