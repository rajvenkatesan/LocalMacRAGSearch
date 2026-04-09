#!/usr/bin/env python3
"""
LocalMacRAG v1.1
────────────────
Single-script RAG over local PDF, Excel, and Word files.

Usage:
    python rag.py

Workflow:
    1. Reads SOURCE_DIRS from .env, parses all supported files
    2. Chunks text, embeds via nomic-embed-text (Ollama), loads into
       an ephemeral in-memory ChromaDB collection
    3. Drops into a REPL — type natural language questions, get answers
       with source citations
    4. Type 'exit' or 'quit' (or press Ctrl-C) to delete the index and exit

Requirements (pip install):
    langchain langchain-community chromadb pymupdf openpyxl pandas
    python-docx python-dotenv

Ollama models required:
    ollama pull nomic-embed-text
    ollama pull llama3          # or mistral / phi3
"""

import os
import sys
import uuid
import signal
import textwrap
from pathlib import Path
from typing import Optional

# ── third-party ──────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_a, **_kw): pass   # graceful fallback if not installed

try:
    import fitz                          # pymupdf
except ImportError:
    fitz = None

try:
    import pandas as pd
    import openpyxl                      # noqa: F401  (ensures xlsx engine available)
except ImportError:
    pd = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    print("[ERROR] chromadb not installed. Run: pip install chromadb")
    sys.exit(1)

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    print("[ERROR] langchain not installed. Run: pip install langchain")
    sys.exit(1)

try:
    from langchain_community.llms import Ollama
    from langchain_community.embeddings import OllamaEmbeddings
except ImportError:
    print("[ERROR] langchain-community not installed. Run: pip install langchain-community")
    sys.exit(1)


# ── config ────────────────────────────────────────────────────────────────────

load_dotenv()

def _env(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()

SOURCE_DIRS: list[str] = [
    d.strip() for d in _env("SOURCE_DIRS", "").split(",") if d.strip()
]
CHUNK_SIZE    = int(_env("CHUNK_SIZE",   "700"))
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "75"))
TOP_K         = int(_env("TOP_K",         "5"))
EMBED_MODEL   =     _env("EMBED_MODEL",  "nomic-embed-text")
LLM_MODEL     =     _env("LLM_MODEL",    "llama3")

SUPPORTED_EXTENSIONS = {".pdf", ".xls", ".xlsx", ".doc", ".docx"}

SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions strictly based on the \
retrieved document excerpts provided below. Follow these rules:
1. Answer only using information present in the excerpts.
2. If the excerpts do not contain enough information to answer, say \
   "I don't have enough information in the indexed documents to answer that."
3. Be concise and accurate.
4. At the end of your answer, always include a "Sources:" section listing \
   each unique source file and page/sheet referenced.
"""


# ── parsers ───────────────────────────────────────────────────────────────────

def parse_pdf(path: Path) -> list[dict]:
    """Return list of {text, page_number} dicts, one per page."""
    if fitz is None:
        print(f"  [SKIP] pymupdf not installed — cannot parse {path.name}")
        return []
    pages = []
    try:
        doc = fitz.open(str(path))
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"text": text, "page_number": i, "sheet_name": None})
        doc.close()
    except Exception as e:
        print(f"  [WARN] Failed to parse PDF {path.name}: {e}")
    return pages


def parse_xlsx(path: Path) -> list[dict]:
    """Return list of {text, sheet_name} dicts, one per sheet."""
    if pd is None:
        print(f"  [SKIP] pandas/openpyxl not installed — cannot parse {path.name}")
        return []
    sheets = []
    try:
        engine = "openpyxl" if path.suffix.lower() == ".xlsx" else "xlrd"
        xf = pd.ExcelFile(str(path), engine=engine)
        for sheet_name in xf.sheet_names:
            df = xf.parse(sheet_name).fillna("")
            text = df.to_string(index=False)
            if text.strip():
                sheets.append({"text": text, "sheet_name": str(sheet_name), "page_number": None})
    except Exception as e:
        print(f"  [WARN] Failed to parse Excel {path.name}: {e}")
    return sheets


def parse_docx(path: Path) -> list[dict]:
    """Return single-element list with full document text."""
    if DocxDocument is None:
        print(f"  [SKIP] python-docx not installed — cannot parse {path.name}")
        return []
    try:
        doc = DocxDocument(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # also grab text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        full_text = "\n\n".join(paragraphs)
        if full_text.strip():
            return [{"text": full_text, "page_number": None, "sheet_name": None}]
    except Exception as e:
        print(f"  [WARN] Failed to parse DOCX {path.name}: {e}")
    return []


def parse_file(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    elif ext in {".xls", ".xlsx"}:
        return parse_xlsx(path)
    elif ext in {".doc", ".docx"}:
        return parse_docx(path)
    return []


# ── file discovery ────────────────────────────────────────────────────────────

def discover_files(source_dirs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw_dir in source_dirs:
        print(f" [INFO] Discovering Folder: {raw_dir}]")
        d = Path(raw_dir).expanduser().resolve()
        if not d.exists():
            print(f"  [WARN] Directory not found: {d}")
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(p)
    return files


# ── ingestion ─────────────────────────────────────────────────────────────────

def ingest(
    files: list[Path],
    collection: chromadb.Collection,
    embedder: OllamaEmbeddings,
) -> int:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    total_chunks = 0

    for path in files:
        sections = parse_file(path)
        if not sections:
            print(f"  [SKIP] No extractable text: {path.name}")
            continue

        file_chunks: list[str] = []
        file_meta:   list[dict] = []

        for sec in sections:
            raw_chunks = splitter.split_text(sec["text"])
            for i, chunk in enumerate(raw_chunks):
                file_chunks.append(chunk)
                file_meta.append({
                    "source_file":  str(path),
                    "file_name":    path.name,
                    "file_type":    path.suffix.lower().lstrip("."),
                    "page_number":  str(sec["page_number"]) if sec["page_number"] else "",
                    "sheet_name":   sec["sheet_name"] if sec["sheet_name"] else "",
                    "chunk_index":  str(i),
                })

        if not file_chunks:
            continue

        # embed in batches of 32 to avoid Ollama timeouts on large files
        batch_size = 32
        for start in range(0, len(file_chunks), batch_size):
            batch_texts = file_chunks[start : start + batch_size]
            batch_meta  = file_meta[start  : start + batch_size]
            try:
                vectors = embedder.embed_documents(batch_texts)
            except Exception as e:
                print(f"  [ERROR] Embedding failed for {path.name} batch {start}: {e}")
                continue

            collection.add(
                ids        = [str(uuid.uuid4()) for _ in batch_texts],
                embeddings = vectors,
                documents  = batch_texts,
                metadatas  = batch_meta,
            )

        total_chunks += len(file_chunks)
        loc = ""
        if sections[0]["page_number"]:
            loc = f"{len(sections)} pages"
        elif sections[0]["sheet_name"]:
            loc = f"{len(sections)} sheets"
        print(f"  ✓ {path.name:<45} ({len(file_chunks)} chunks{', ' + loc if loc else ''})")

    return total_chunks


# ── query ─────────────────────────────────────────────────────────────────────

def build_prompt(question: str, chunks: list[str], metadatas: list[dict]) -> str:
    context_parts = []
    for i, (chunk, meta) in enumerate(zip(chunks, metadatas), start=1):
        loc = ""
        if meta.get("page_number"):
            loc = f" (page {meta['page_number']})"
        elif meta.get("sheet_name"):
            loc = f" (sheet: {meta['sheet_name']})"
        context_parts.append(f"[{i}] {meta.get('file_name', 'unknown')}{loc}:\n{chunk}")

    context_block = "\n\n".join(context_parts)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== Retrieved document excerpts ===\n{context_block}\n\n"
        f"=== Question ===\n{question}"
    )


def query(
    question: str,
    collection: chromadb.Collection,
    embedder: OllamaEmbeddings,
    llm: Ollama,
) -> None:
    # embed the question
    try:
        q_vector = embedder.embed_query(question)
    except Exception as e:
        print(f"[ERROR] Embedding query failed: {e}")
        return

    # retrieve top-k chunks
    results = collection.query(
        query_embeddings=[q_vector],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas"],
    )

    docs      = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not docs:
        print("\nNo relevant content found in the indexed documents.\n")
        return

    prompt = build_prompt(question, docs, metadatas)

    # stream response
    print("\nAssistant: ", end="", flush=True)
    try:
        for token in llm.stream(prompt):
            print(token, end="", flush=True)
    except Exception as e:
        print(f"\n[ERROR] LLM call failed: {e}")
        return
    print("\n")


# ── cleanup ───────────────────────────────────────────────────────────────────

def cleanup(client: chromadb.Client, collection_name: str) -> None:
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    print("\n[LocalMacRAG] Index cleared. Goodbye.")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(textwrap.dedent("""
    ╔══════════════════════════════════════╗
    ║        LocalMacRAG  v1.1             ║
    ║  Local RAG · Fully offline · No logs ║
    ╚══════════════════════════════════════╝
    """))

    # ── validate config ───────────────────────────────────────────────────────
    if not SOURCE_DIRS:
        print("[ERROR] SOURCE_DIRS is not set. Add it to your .env file.")
        print("  Example:  SOURCE_DIRS=/Users/you/Documents,/Users/you/Downloads")
        sys.exit(1)

    # ── discover files ────────────────────────────────────────────────────────
    print("[LocalMacRAG] Scanning directories...")
    for d in SOURCE_DIRS:
        print(f"  → {d}")
    files = discover_files(SOURCE_DIRS)

    if not files:
        print("\n[ERROR] No supported files found in SOURCE_DIRS.")
        print("  Supported: .pdf  .xls  .xlsx  .doc  .docx")
        sys.exit(1)

    print(f"\n[LocalMacRAG] Found {len(files)} file(s). Ingesting...\n")

    # ── init ChromaDB (in-memory, ephemeral) ──────────────────────────────────
    chroma_client    = chromadb.Client(Settings(anonymized_telemetry=False))
    collection_name  = f"localrag_{uuid.uuid4().hex[:8]}"
    collection       = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # ── init Ollama clients ───────────────────────────────────────────────────
    try:
        embedder = OllamaEmbeddings(model=EMBED_MODEL)
        llm      = Ollama(model=LLM_MODEL)
    except Exception as e:
        print(f"[ERROR] Could not initialise Ollama: {e}")
        print("  Make sure Ollama is running:  ollama serve")
        sys.exit(1)

    # ── register cleanup for Ctrl-C and SIGTERM ───────────────────────────────
    def _signal_handler(sig, frame):
        cleanup(chroma_client, collection_name)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ── ingest ────────────────────────────────────────────────────────────────
    try:
        total_chunks = ingest(files, collection, embedder)
    except Exception as e:
        print(f"\n[ERROR] Ingestion failed: {e}")
        cleanup(chroma_client, collection_name)
        sys.exit(1)

    print(f"\n[LocalMacRAG] Index ready. {len(files)} file(s), {total_chunks} chunks.")
    print(f"  Embedding model : {EMBED_MODEL}")
    print(f"  LLM             : {LLM_MODEL}")
    print(f"  Top-k retrieval : {TOP_K}")
    print("\nType your question below. Type 'exit' or 'quit' to stop.\n")
    print("─" * 60)

    # ── REPL loop ─────────────────────────────────────────────────────────────
    try:
        while True:
            try:
                user_input = input("You> ").strip()
            except EOFError:
                break   # non-interactive / piped input ended

            if not user_input:
                continue

            if user_input.lower() in {"exit", "quit", "q"}:
                break

            query(user_input, collection, embedder, llm)

    finally:
        cleanup(chroma_client, collection_name)


if __name__ == "__main__":
    main()
