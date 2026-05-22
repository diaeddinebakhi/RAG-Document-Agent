"""
Retriever configuration.

Uses Maximum Marginal Relevance (MMR) to balance relevance
and diversity in retrieved chunks — avoids returning near-duplicate
passages from the same section of a document.
"""

from langchain_community.vectorstores import FAISS
from langchain.schema.retriever import BaseRetriever


def build_retriever(
    vectorstore: FAISS,
    top_k: int = 4,
    fetch_k: int = 20,
    lambda_mult: float = 0.7,
) -> BaseRetriever:
    """
    Build an MMR retriever from a FAISS vector store.

    Args:
        vectorstore : The FAISS index to search.
        top_k       : Number of chunks to return per query.
        fetch_k     : Candidate pool size before MMR re-ranking.
        lambda_mult : MMR diversity trade-off (0 = max diversity, 1 = max relevance).

    Returns:
        A LangChain BaseRetriever.
    """
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": top_k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult,
        },
    )
