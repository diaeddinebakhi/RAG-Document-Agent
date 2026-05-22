"""
RAG chain — combines retriever + LLM into a conversational agent
with source citations and multi-turn memory.

Chain flow:
  1. Condense follow-up question + chat history → standalone question
  2. Retrieve top-k chunks (MMR)
  3. Generate grounded answer with source citations
  4. Return answer + source_documents for display
"""

from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.schema.retriever import BaseRetriever
from langchain_core.language_models import BaseChatModel


# ── System prompt ──────────────────────────────────────────────────────────
QA_PROMPT_TEMPLATE = """You are a precise and helpful document assistant.
Answer the question using ONLY the context passages provided below.

Rules:
- If the answer is present in the context, answer clearly and concisely.
- Always cite the source(s) at the end of your answer in the format: [Source: <filename or URL>].
- If multiple sources support the answer, cite all of them.
- If the answer is NOT in the context, say: "I could not find this information in the provided documents."
- Do NOT make up information or use external knowledge.

Context:
{context}

Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=QA_PROMPT_TEMPLATE,
)

# ── Condense prompt (converts follow-up questions to standalone) ────────────
CONDENSE_PROMPT_TEMPLATE = """Given the conversation history below and a follow-up question,
rephrase the follow-up as a complete standalone question that contains all necessary context.
If the follow-up is already standalone, return it unchanged.

Chat History:
{chat_history}

Follow-up: {question}

Standalone question:"""

CONDENSE_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template=CONDENSE_PROMPT_TEMPLATE,
)


# ── Chain factory ──────────────────────────────────────────────────────────
def build_rag_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever,
) -> ConversationalRetrievalChain:
    """
    Build a ConversationalRetrievalChain with:
      - custom QA prompt (citations enforced)
      - custom condense prompt (follow-up resolution)
      - source_documents returned for display
    """
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        condense_question_prompt=CONDENSE_PROMPT,
        return_source_documents=True,
        verbose=False,
    )
    return chain
