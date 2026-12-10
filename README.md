# Jeep Manual RAG

Ask a question about the 2023 Jeep Gladiator owner's manual and get a short answer
that cites the exact page and column it came from.

This is a small Retrieval-Augmented Generation (RAG) project built for
Advanced AI course. Everything runs locally: no API
keys, and nothing leaves your computer.

## How it works

1. **Index** – the manual PDF is cut into about 1,500 short passages, each labelled
   with its page and column (for example `P45-C2-1`).
2. **Retrieve** – your question is compared with every passage and the 3 closest
   are kept. Search is TF-IDF by default, or MiniLM embeddings with `--dense`.
3. **Augment** – the question and those 3 passages are combined into one prompt.
4. **Generate** – a small local model (Qwen 2.5, 1.5B, served by Ollama) writes the
   answer using only those passages, and cites the passage IDs it used.
5. **Check** – a citation is accepted only if that passage was really retrieved.
   If the manual has no answer, the app says so instead of guessing.

## What is in the repo

| File | Role |
|---|---|
| `manual.py` | Reads the PDF and creates the labelled passages |
| `rag.py` | The index, the search, and the answer generation |
| `server.py` | MCP server with two tools: `search_handbook` and `ask_handbook` |
| `ui.py` | Browser UI (an MCP client) |
| `demo.py` | Terminal version of the same client |
| `evaluate.py` | Retrieval test on 8 hand-checked questions |

## Result

On 8 hand-checked questions from the DelucionQA test set, TF-IDF retrieval finds a
correct passage in the top 3 for 7 of them (Hit@3 = 7/8, MRR@3 = 0.875).
This measures retrieval only; generated answers are not scored yet.

## Limits and next steps

- Small test set (8 questions).
- No reranker, and the two search methods are not combined.
- Next: reranking, hybrid retrieval, and scoring the written answers.
