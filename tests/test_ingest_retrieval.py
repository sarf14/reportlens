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


def test_index_roundtrip_preserves_unicode(tmp_path):
    # Regression: annual reports are full of non-latin-1 characters (e.g. the rupee sign);
    # persistence must force utf-8 or it crashes on Windows (cp1252) when saving chunks.jsonl.
    from reportlens.schemas import Chunk

    chunks = [Chunk(chunk_id="u1", company="Acme Motors", fiscal_year="FY2025", doc_type="annual_report",
                    source_file="x.pdf", page=1, kind="table", section="",
                    text="Total borrowings ₹1,420 crore — down 23% from ₹1,850 crore")]
    HybridIndex(chunks, HashingEmbedder()).save(tmp_path / "idx")
    loaded = HybridIndex.load(tmp_path / "idx", HashingEmbedder())
    assert loaded.chunks[0].text == chunks[0].text and "₹" in loaded.chunks[0].text


def test_split_text_respects_limit():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(10))
    parts = split_text(text, max_words=300, overlap_words=30)
    assert len(parts) > 3 and all(len(p.split()) <= 450 for p in parts)


def test_reranker_receives_metadata_prefixed_text(data_dir):
    # Regression: the reranker must see the company/year prefix (not raw chunk.text),
    # or it cannot tell near-identical table chunks from different companies apart.
    index = HybridIndex(_build(data_dir), HashingEmbedder())
    captured: list[str] = []

    class Stub:
        def score(self, query, texts):
            captured.extend(texts)
            return list(range(len(texts)))

    index.search("total borrowings", company="Acme", reranker=Stub())
    assert captured and all("Acme Motors" in t and "FY202" in t for t in captured)


def test_search_mode_isolates_retrievers(data_dir):
    index = HybridIndex(_build(data_dir), HashingEmbedder())
    for mode in ("dense", "bm25"):
        hits = index.search("total borrowings", k=3, mode=mode)
        assert hits, f"no hits in mode={mode}"
        assert all(h.sources == [mode] for h in hits)
    hits = index.search("total borrowings", k=3, mode="hybrid")
    assert hits and any(set(h.sources) == {"dense", "bm25"} for h in hits)


def test_table_to_markdown_pads_ragged_rows():
    md = table_to_markdown([["A", "B", "C"], ["1", None], [None, None, None]])
    assert md.splitlines()[2] == "| 1 |  |  |"
