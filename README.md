# RAG Document Agent

> A LangChain-powered Retrieval-Augmented Generation agent that answers questions
> over **PDF files and web pages**, cites its sources, and remembers conversation history.
> Supports **GPT-4o, GPT-3.5-turbo, LLaMA 4, and DeepSeek R1** as interchangeable backends.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?style=flat)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Store-blue?style=flat)
![MiniLM](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-orange?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## What it does

```
PDF files  ─┐
             ├─► Chunk ─► Embed (MiniLM) ─► FAISS index ─► MMR retrieval ─► LLM ─► Cited answer
Web pages  ─┘                                                                  ▲
                                                             Chat history ─────┘
```

- **Multi-source ingestion** — PDFs (single file or directory) and web URLs in one command
- **Semantic chunking** — `RecursiveCharacterTextSplitter` with configurable size and overlap
- **MMR retrieval** — Maximum Marginal Relevance balances relevance and chunk diversity
- **Source citations** — every answer includes the filename / URL it was grounded in
- **Conversation memory** — follow-up questions resolve correctly across turns (rolling 10-turn window)
- **Multi-LLM** — swap backends with `--model`; no code changes needed

---

## Quick Start

### Installation

```bash
git clone https://github.com/<your-username>/rag-document-agent.git
cd rag-document-agent
pip install -r requirements.txt
```

### Set API keys

```bash
export OPENAI_API_KEY="sk-..."        # for gpt-4o / gpt-3.5-turbo
export DEEPSEEK_API_KEY="..."         # for deepseek-r1
export LLAMA_API_KEY="..."            # for llama4
```

### Run interactive chat

```bash
# Over a folder of PDFs
python src/agent.py --sources data/docs/ --model gpt-4o

# Over a single PDF + a web page
python src/agent.py --sources report.pdf https://arxiv.org/abs/2305.14871 --model deepseek-r1

# Load a previously built index (no re-ingestion)
python src/agent.py --index-dir .index/ --model llama4
```

### Single-query mode

```bash
python src/agent.py \
  --sources data/docs/ \
  --query "What are the main findings?" \
  --model gpt-4o
```

---

## Example session

```
============================================================
  RAG Document Agent  |  model: gpt-4o
  Type 'exit' to quit · 'history' to view chat · 'reset' to clear memory
============================================================

You: What is the ClusterLLM paper about?

Agent: ClusterLLM is a framework that uses Large Language Models (LLMs) to guide
text clustering. It addresses two challenges: finding the right embedding space
(perspective) and determining the optimal number of clusters (granularity).

  📄 Sources:
    • data/docs/clusterllm.pdf  (page 1)
    • data/docs/clusterllm.pdf  (page 3)

You: How does it reduce API costs?

Agent: It uses a Proxy Teacher strategy that routes easy examples to a fast
CrossEncoder model and only sends ambiguous cases to the LLM, reducing
API calls by approximately 80%.

  📄 Sources:
    • data/docs/clusterllm.pdf  (page 2)
```

---

## Architecture

```
src/
├── agent.py        # CLI entrypoint — interactive loop + single-query mode
├── ingest.py       # PDF + web loaders, chunking, FAISS index build/load
├── models.py       # LLM factory (GPT-4o, GPT-3.5, LLaMA 4, DeepSeek R1)
├── retriever.py    # MMR retriever configuration
├── chain.py        # ConversationalRetrievalChain + custom prompts
├── memory.py       # Rolling conversation history store
└── evaluate.py     # BERTScore + source-recall evaluation script
```

---

## Configuration

| Flag | Default | Description |
|---|---|---|
| `--sources` | — | PDF paths, directories, or URLs to ingest |
| `--model` | `gpt-4o` | LLM backend (`gpt-4o`, `gpt-3.5-turbo`, `llama4`, `deepseek-r1`) |
| `--top-k` | `4` | Chunks retrieved per query |
| `--index-dir` | `.index` | Where to save / load the FAISS index |
| `--rebuild-index` | `False` | Force re-ingestion even if index exists |
| `--query` | — | Non-interactive single query |

---

## Evaluation

Run BERTScore and source-recall evaluation on a labeled set of QA pairs:

```bash
python src/evaluate.py \
  --sources data/docs/ \
  --eval-file data/eval_pairs.json \
  --model gpt-4o
```

Edit `data/eval_pairs.json` to add your question-answer pairs:

```json
[
  {
    "question": "What methodology is described?",
    "reference": "Expected answer text here.",
    "expected_source": "report.pdf"
  }
]
```

Output includes BERTScore F1 and source recall per model, saved to `results/eval_<model>.json`.

---

## Adding a New LLM

Add a branch in `src/models.py`:

```python
if name == "my-model":
    return ChatOpenAI(
        model="my-model-id",
        api_key=os.getenv("MY_API_KEY"),
        base_url="https://api.my-provider.com/v1",
    )
```

Then use it immediately:

```bash
python src/agent.py --sources data/docs/ --model my-model
```

---

## Tech Stack

| Component | Library / Model |
|---|---|
| Orchestration | `LangChain` 0.2+ |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | `FAISS` (CPU) |
| Retrieval strategy | Maximum Marginal Relevance (MMR) |
| PDF loading | `PyPDFLoader` (LangChain) |
| Web loading | `WebBaseLoader` + `BeautifulSoup4` |
| LLM backends | OpenAI, Meta LLaMA 4, DeepSeek R1 |
| Evaluation | `bert-score` |

---

## Author

**BAKHI Dia Eddine** — AI Engineer · LLM/RAG Systems · Paris  
[LinkedIn](https://linkedin.com/in/your-handle) · [GitHub](https://github.com/your-handle)

---

## License

MIT
