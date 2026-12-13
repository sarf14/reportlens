from reportlens.ingest.build_index import read_manifest
from reportlens.ingest.chunk import chunk_blocks, split_text
from reportlens.ingest.pdf import extract_pdf, table_to_markdown
from reportlens.retrieval.embed import HashingEmbedder
from reportlens.retrieval.index import HybridIndex


def _build(data_dir):
    chunks = []
    for meta in read_manifest(data_dir / "manifest.csv"):
        chunks += chunk_blocks(extract_pdf(data_dir / "raw" / meta.file), meta)
    return chunks


def test_tables_are_extracted_as_markdown(data_dir):
    chunks = _build(data_dir)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 4
    acme25 = next(c for c in tables if c.company == "Acme Motors" and c.fiscal_year == "FY2025")
    assert "| Total borrowings | 1,420 |" in acme25.text
    assert acme25.page == 2


def test_table_numbers_not_duplicated_in_prose(data_dir):
    chunks = _build(data_dir)
    prose = " ".join(c.text for c in chunks if c.kind == "text")
    assert "1,420" not in prose  # lives only in the table chunk


def test_hybrid_search_with_filters(data_dir):
    index = HybridIndex(_build(data_dir), HashingEmbedder())
    hits = index.search("total borrowings", company="Acme", fiscal_year="FY2024", k=3)
    assert hits and hits[0].chunk.kind == "table"
    assert all(h.chunk.company == "Acme Motors" and h.chunk.fiscal_year == "FY2024" for h in hits)
    assert "1,850" in hits[0].chunk.text


def test_index_roundtrip(data_dir, tmp_path):
    index = HybridIndex(_build(data_dir), HashingEmbedder())
    index.save(tmp_path / "idx")
    loaded = HybridIndex.load(tmp_path / "idx", HashingEmbedder())
    assert len(loaded.chunks) == len(index.chunks)
    assert loaded.companies() == {"Acme Motors": ["FY2024", "FY2025"], "Zenith Bank": ["FY2024", "FY2025"]}


def test_split_text_respects_limit():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(10))
    parts = split_text(text, max_words=300, overlap_words=30)
    assert len(parts) > 3 and all(len(p.split()) <= 450 for p in parts)


def test_table_to_markdown_pads_ragged_rows():
    md = table_to_markdown([["A", "B", "C"], ["1", None], [None, None, None]])
    assert md.splitlines()[2] == "| 1 |  |  |"
