# Advanced RAG: Hybrid Search + Reranking

An educational Advanced Retrieval-Augmented Generation (RAG) project built with LangChain. It combines keyword and semantic retrieval, fuses the result rankings, reranks candidate passages, and generates a grounded answer.

## Architecture

1. Load a PDF with `PyPDFLoader`.
2. Split the document with `RecursiveCharacterTextSplitter`.
3. Generate embeddings with Gemini Embeddings.
4. Retrieve candidates independently with FAISS (semantic search) and BM25 (keyword search).
5. Combine both ranked result lists with `EnsembleRetriever` using Reciprocal Rank Fusion (RRF).
6. Rerank candidates with Cohere Rerank through `ContextualCompressionRetriever`.
7. Pass the selected context to Gemini through an LCEL RAG chain.

## Tech stack

- Python
- LangChain / LCEL
- Google Gemini (`gemini-embedding-001`, `gemini-3.5-flash-lite`)
- FAISS
- BM25 (`rank-bm25`)
- Cohere Rerank (`rerank-v3.5`)

## Project structure

```text
Advanced-RAG-Hybrid-Search-Reranking/
├── Advanced_RAG.ipynb
├── data/                  # Add your own PDF here (ignored by Git)
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

1. Clone the repository and enter the folder.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

4. Create API keys for Google Gemini and Cohere. Copy `.env.example` to `.env` and fill in your keys, or enter them when prompted by the notebook. Never commit `.env`.
5. Create a `data` folder and place your PDF at `data/your_document.pdf`.
6. Start Jupyter and run `Advanced_RAG.ipynb` from top to bottom:

```bash
jupyter notebook
```

## Environment variables

- `GOOGLE_API_KEY`: Google AI Studio API key.
- `COHERE_API_KEY`: Cohere API key.

The notebook uses `getpass` when these variables are not set, so secrets are not echoed in notebook output.

## Important notes

- FAISS and BM25 run locally. Gemini embeddings, Gemini generation, and Cohere reranking use external APIs.
- Provider model availability, quotas, and pricing may change.
- This repository contains an educational implementation, not a benchmarked production system. Evaluate retrieval quality on your own dataset before relying on it.
- The notebook has not been executed against live provider credentials in the environment where this repository was prepared.

## License

MIT License. See [LICENSE](LICENSE).
