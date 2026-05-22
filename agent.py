"""
RAG Document Agent
------------------
A LangChain-powered retrieval-augmented generation agent that works on
PDF files and web pages, supports multiple LLMs, returns cited answers,
and maintains multi-turn conversation memory.

Usage:
    # Interactive chat
    python src/agent.py --sources data/docs/ --model gpt-4o

    # Single query
    python src/agent.py --sources data/docs/ https://example.com/article \
                        --query "What is the main argument?" --model deepseek-r1

    # Load a saved index
    python src/agent.py --index-dir .index/ --model llama4
"""

import argparse
import sys
from pathlib import Path

from ingest import build_index, load_index
from retriever import build_retriever
from chain import build_rag_chain
from models import get_llm
from memory import ConversationStore


def run_interactive(chain, store: ConversationStore, model_name: str):
    print(f"\n{'='*60}")
    print(f"  RAG Document Agent  |  model: {model_name}")
    print(f"  Type 'exit' to quit · 'history' to view chat · 'reset' to clear memory")
    print(f"{'='*60}\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() == "exit":
            print("Goodbye.")
            break
        if query.lower() == "history":
            store.print_history()
            continue
        if query.lower() == "reset":
            store.reset()
            print("Memory cleared.\n")
            continue

        history = store.get_history()
        result  = chain.invoke({"question": query, "chat_history": history})

        answer  = result["answer"]
        sources = result.get("source_documents", [])

        print(f"\nAgent: {answer}")
        _print_sources(sources)
        print()

        store.add(query, answer)


def _print_sources(docs: list) -> None:
    if not docs:
        return
    seen = set()
    print("\n  📄 Sources:")
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{src}" + (f"  (page {page + 1})" if page is not None else "")
        if label not in seen:
            print(f"    • {label}")
            seen.add(label)


def main():
    parser = argparse.ArgumentParser(description="RAG Document Agent")
    parser.add_argument(
        "--sources", nargs="*", default=[],
        help="Paths to PDFs / directories, or URLs to ingest",
    )
    parser.add_argument(
        "--index-dir", default=".index",
        help="Directory to save / load the FAISS index",
    )
    parser.add_argument(
        "--model", default="gpt-4o",
        choices=["gpt-4o", "gpt-3.5-turbo", "llama4", "deepseek-r1"],
        help="LLM backend to use",
    )
    parser.add_argument(
        "--query", default=None,
        help="Single query (non-interactive mode)",
    )
    parser.add_argument(
        "--top-k", type=int, default=4,
        help="Number of chunks to retrieve per query",
    )
    parser.add_argument(
        "--rebuild-index", action="store_true",
        help="Force re-ingestion even if a saved index exists",
    )

    args = parser.parse_args()
    index_path = Path(args.index_dir)

    # Build or load vector index
    if args.sources and (args.rebuild_index or not index_path.exists()):
        print("Ingesting documents…")
        vectorstore = build_index(args.sources, index_path)
    elif index_path.exists():
        print(f"Loading index from {index_path}…")
        vectorstore = load_index(index_path)
    else:
        print("Error: provide --sources or a saved --index-dir.")
        sys.exit(1)

    llm       = get_llm(args.model)
    retriever = build_retriever(vectorstore, top_k=args.top_k)
    chain     = build_rag_chain(llm, retriever)
    store     = ConversationStore()

    if args.query:
        # Single-shot mode
        result  = chain.invoke({"question": args.query, "chat_history": []})
        print(f"\nAnswer: {result['answer']}")
        _print_sources(result.get("source_documents", []))
    else:
        run_interactive(chain, store, args.model)


if __name__ == "__main__":
    main()
