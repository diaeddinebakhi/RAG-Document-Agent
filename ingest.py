"""
Document ingestion pipeline.

Supports:
  - PDF files (via PyPDFLoader)
  - Directories of PDFs
  - Web pages / URLs (via WebBaseLoader)

Chunks documents with RecursiveCharacterTextSplitter,
embeds with sentence-transformers (all-MiniLM-L6-v2),
and persists a FAISS vector store to disk.
"""

from pathlib import Path
from typing import Union

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ── Embedding model ────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Loaders ────────────────────────────────────────────────────────────────
def _load_source(source: str) -> list[Document]:
    """Route a single source string to the correct loader."""
    path = Path(source)

    if source.startswith("http://") or source.startswith("https://"):
        print(f"  [web]  {source}")
        loader = WebBaseLoader(source)
        return loader.load()

    if path.is_dir():
        docs = []
        pdfs = list(path.glob("**/*.pdf"))
        if not pdfs:
            print(f"  [warn] No PDFs found in {path}")
        for pdf in pdfs:
            print(f"  [pdf]  {pdf}")
            docs.extend(PyPDFLoader(str(pdf)).load())
        return docs

    if path.suffix.lower() == ".pdf":
        print(f"  [pdf]  {path}")
        return PyPDFLoader(str(path)).load()

    print(f"  [warn] Unsupported source (skipping): {source}")
    return []


def _load_all(sources: list[str]) -> list[Document]:
    docs = []
    for src in sources:
        docs.extend(_load_source(src))
    print(f"  Loaded {len(docs)} document page(s) from {len(sources)} source(s).")
    return docs


# ── Chunking ───────────────────────────────────────────────────────────────
def _chunk(docs: list[Document], chunk_size: int = 512, overlap: int = 64) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks (size={chunk_size}, overlap={overlap}).")
    return chunks


# ── Index build / load ─────────────────────────────────────────────────────
def build_index(
    sources: list[str],
    index_dir: Path,
    chunk_size: int = 512,
    overlap: int = 64,
) -> FAISS:
    """Ingest sources, embed, build FAISS index, save to disk."""
    docs   = _load_all(sources)
    chunks = _chunk(docs, chunk_size, overlap)

    embeddings   = _get_embeddings()
    vectorstore  = FAISS.from_documents(chunks, embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f"  Index saved → {index_dir}")
    return vectorstore


def load_index(index_dir: Path) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    embeddings = _get_embeddings()
    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"  Index loaded from {index_dir}  ({vectorstore.index.ntotal} vectors).")
    return vectorstore
