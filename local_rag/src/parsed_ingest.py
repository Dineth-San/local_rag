"""Ingest a parsed document (chunks.json from layout_parser.py) into the RAG collection.

Run this from your RAG project folder (the one with document_processor.py), in the RAG
project's environment, not in cv-lab:

    uv run python parsed_ingest.py /path/to/cv-lab/src/parsed/test__doclaynet_best/chunks.json
    uv run python parsed_ingest.py /path/to/chunks.json --replace

The document ID is the PDF's content hash, the same ID document_processor.py uses. So if the
PDF is already in the collection, the ingest is skipped unless you pass --replace, which first
deletes the old version. Use --replace to compare two layout models: parse the PDF with each,
then ingest one at a time and ask the same questions.
"""

import argparse
import json
from pathlib import Path

from langchain_core.documents import Document


def load_parsed(chunks_path: Path) -> dict:
    data = json.loads(Path(chunks_path).read_text())
    for key in ("doc_id", "source", "chunks"):
        if key not in data:
            raise SystemExit(f"{chunks_path} is not a chunks.json from layout_parser.py (missing '{key}')")
    return data


def chunks_to_documents(data: dict, base_dir: Path) -> list[Document]:
    """One LangChain Document per chunk. metadata['type'] stays 'chunk' so tools.py still finds
    them; the layout type (text / table / figure) goes in metadata['block_type']."""
    docs = []
    for i, c in enumerate(data["chunks"]):
        metadata = {
            "doc_id": data["doc_id"],
            "source": data["source"],
            "page": c["page"],
            "page_end": c["page_end"],
            "section": c["section"],
            "block_type": c["type"],
            "type": "chunk",
            "chunk_index": i,
            "layout_model": data.get("layout_model", ""),
        }
        if c.get("label"):  # figure/table label and the sentences that mention it
            metadata["label"] = c["label"]
            metadata["mentioned_by"] = c.get("mentioned_by", [])
            metadata["n_mentions"] = c.get("n_mentions", 0)
        if c.get("mentions"):  # labels this text chunk refers to
            metadata["mentions"] = c["mentions"]
        if c.get("context"):  # rendered bundle: caption + mentioning sentences + neighbors
            metadata["context"] = c["context"]
        if c.get("image"):  # absolute path to the table/figure crop, used by the vision tool
            metadata["image_path"] = str((Path(base_dir) / c["image"]).resolve())
            metadata["caption"] = c.get("caption", "")
            metadata["described"] = c["type"] == "figure" and bool(data.get("vlm"))
        docs.append(Document(page_content=c["text"], metadata=metadata))
    return docs


def ingest_parsed(chunks_path: str, replace: bool = False) -> dict:
    import document_processor as dp  # imported here so the conversion code above is testable alone

    chunks_path = Path(chunks_path)
    data = load_parsed(chunks_path)
    doc_id, source = data["doc_id"], data["source"]

    if dp.document_exists(doc_id):
        if not replace:
            return {"doc_id": doc_id, "chunks": 0, "skipped": True}
        dp.delete_document(doc_id)

    docs = chunks_to_documents(data, chunks_path.parent)
    if not docs:
        raise SystemExit("The parsed file has no chunks.")

    # Overview summary (used by get_document_overview): built from text chunks only.
    text_chunks = [Document(page_content=c["text"]) for c in data["chunks"] if c["type"] == "text"]
    summary = dp.summarize_document(text_chunks or docs, source)
    summary_doc = Document(
        page_content=summary,
        metadata={"doc_id": doc_id, "source": source, "page": 0, "type": "summary"},
    )

    dp.get_vector_store().add_documents(docs + [summary_doc])
    return {"doc_id": doc_id, "chunks": len(docs), "skipped": False,
            "by_type": {t: sum(d.metadata["block_type"] == t for d in docs) for t in ("text", "table", "figure")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("chunks_json")
    ap.add_argument("--replace", action="store_true", help="delete the existing version of this document first")
    args = ap.parse_args()

    result = ingest_parsed(args.chunks_json, replace=args.replace)
    if result["skipped"]:
        print(f"Already in the collection (doc_id {result['doc_id']}). Use --replace to swap it.")
    else:
        print(f"Ingested {result['chunks']} chunks {result['by_type']} (doc_id {result['doc_id']}).")
        print("Open the app: the document is in the Library and ready for questions.")


if __name__ == "__main__":
    main()