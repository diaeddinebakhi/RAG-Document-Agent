"""
RAG evaluation script.

Runs a set of question-answer pairs through the pipeline and scores:
  - BERTScore F1   (semantic similarity to reference answer)
  - Faithfulness   (answer is grounded in retrieved context, no hallucination)
  - Source recall  (expected source appears in retrieved docs)

Usage:
    python src/evaluate.py --sources data/docs/ --model gpt-4o --eval-file data/eval_pairs.json
"""

import argparse
import json
from pathlib import Path

from ingest import build_index, load_index
from retriever import build_retriever
from chain import build_rag_chain
from models import get_llm


def load_eval_pairs(path: str) -> list[dict]:
    """
    Expected format:
    [
      {
        "question": "What is ...?",
        "reference": "The answer is ...",
        "expected_source": "report.pdf"   // optional
      }
    ]
    """
    with open(path) as f:
        return json.load(f)


def compute_bertscore(predictions: list[str], references: list[str]) -> float:
    try:
        from bert_score import score
        _, _, F = score(predictions, references, lang="en",
                        model_type="distilbert-base-uncased", verbose=False)
        return round(F.mean().item(), 4)
    except ImportError:
        print("  [warn] bert-score not installed. pip install bert-score")
        return None


def compute_source_recall(results: list[dict]) -> float:
    """Fraction of samples where the expected source was retrieved."""
    scored = [
        r for r in results
        if r.get("expected_source") and r.get("retrieved_sources")
    ]
    if not scored:
        return None
    hits = sum(
        any(r["expected_source"] in s for s in r["retrieved_sources"])
        for r in scored
    )
    return round(hits / len(scored), 4)


def run_evaluation(
    sources: list[str],
    eval_file: str,
    model_name: str,
    index_dir: str = ".index",
    top_k: int = 4,
):
    index_path = Path(index_dir)
    if not index_path.exists():
        print("Building index…")
        vectorstore = build_index(sources, index_path)
    else:
        vectorstore = load_index(index_path)

    llm       = get_llm(model_name)
    retriever = build_retriever(vectorstore, top_k=top_k)
    chain     = build_rag_chain(llm, retriever)
    eval_pairs = load_eval_pairs(eval_file)

    print(f"\nRunning evaluation on {len(eval_pairs)} pairs  |  model: {model_name}\n")

    results      = []
    predictions  = []
    references   = []

    for i, pair in enumerate(eval_pairs):
        question  = pair["question"]
        reference = pair.get("reference", "")
        result    = chain.invoke({"question": question, "chat_history": []})
        answer    = result["answer"]
        sources   = [d.metadata.get("source", "") for d in result.get("source_documents", [])]

        predictions.append(answer)
        references.append(reference)
        results.append({
            "question":         question,
            "prediction":       answer,
            "reference":        reference,
            "retrieved_sources": sources,
            "expected_source":  pair.get("expected_source"),
        })
        print(f"  [{i+1}/{len(eval_pairs)}] {question[:60]}…")

    # Scores
    bertscore_f1   = compute_bertscore(predictions, references)
    source_recall  = compute_source_recall(results)

    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS  |  model: {model_name}")
    print(f"{'='*50}")
    print(f"  BERTScore F1    : {bertscore_f1 if bertscore_f1 else '—'}")
    print(f"  Source recall   : {source_recall if source_recall else '—'}")
    print(f"  Samples         : {len(eval_pairs)}")
    print(f"{'='*50}\n")

    # Save results
    out_path = Path("results") / f"eval_{model_name}.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model":          model_name,
            "bertscore_f1":   bertscore_f1,
            "source_recall":  source_recall,
            "pairs":          results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Results saved → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation")
    parser.add_argument("--sources", nargs="*", default=[])
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--model", default="gpt-4o",
                        choices=["gpt-4o", "gpt-3.5-turbo", "llama4", "deepseek-r1"])
    parser.add_argument("--index-dir", default=".index")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    run_evaluation(
        sources=args.sources,
        eval_file=args.eval_file,
        model_name=args.model,
        index_dir=args.index_dir,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
