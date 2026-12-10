# Ask the 2023 Jeep Gladiator manual

A small Python RAG application with an MCP client and server. The knowledge source is the owner's manual in the Hugging Face DelucionQA release. The course slides informed the architecture. The test questions are kept in a separate directory.

## Start with one search

Extract the ZIP and open a terminal in the folder containing this README. Use Python 3.11 or 3.12. The PDF is included, and the first search needs no model download.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py search "How do I activate Uconnect voice recognition?"
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py search "How do I activate Uconnect voice recognition?"
```

Look for **P45-C2-1**. Open the PDF in data/ and jump to **PDF page 45**. The middle column covers Uconnect voice commands. The printed page label is **43**. All app citations use the PDF viewer page number starting at 1. C2 means the middle column and the final number identifies the chunk within it.

## Ask questions with local models

Install and open [Ollama](https://ollama.com/download). Run the following in a terminal.

```text
ollama pull qwen2.5:1.5b
ollama pull all-minilm:22m
```

If the service isn't running, open the Ollama app or start `ollama serve` in another terminal. Choose your launch command below.

| Task | Windows PowerShell | macOS or Linux |
| --- | --- | --- |
| Start immediately with lexical search and generated answers | `.\.venv\Scripts\python.exe demo.py` | `.venv/bin/python demo.py` |
| Fast semantic demo (four pages) | `.\.venv\Scripts\python.exe demo.py --dense --sample` | `.venv/bin/python demo.py --dense --sample` |
| Prepare the dense index and evaluate it before class | `.\.venv\Scripts\python.exe evaluate.py --dense` | `.venv/bin/python evaluate.py --dense` |
| Start the semantic RAG demo | `.\.venv\Scripts\python.exe demo.py --dense` | `.venv/bin/python demo.py --dense` |
| Evaluate lexical search | `.\.venv\Scripts\python.exe evaluate.py` | `.venv/bin/python evaluate.py` |

The four-page demo searches PDF pages 45, 46, 65 and 200, covering voice recognition, mirrors, the wireless speaker and mobile apps. Omit --sample to search the full manual body. The ZIP includes a small MiniLM embedding cache for the four-page demo. If the cache is absent or the extracted text changes, the app rebuilds it. The first full-manual dense run embeds the selected passages in batches and writes a local .cache/ file. Let it finish before the screen share. Later runs reuse it. Search uses MiniLM, and ask uses Qwen to generate an answer from the retrieved passages. If Qwen is unavailable, the app displays the retrieved evidence and model status.

At the `jeep>` prompt, enter each line separately.

```text
search How do I activate Uconnect voice recognition?
ask How do I activate Uconnect voice recognition?
ask How should I charge the wireless speaker?
ask What is my personal Bluetooth pairing PIN?
quit
```

For the first question, compare the answer against PDF page 45. For the second topic, check PDF page 65 and look for the dock and power-adapter options. The personal PIN question tests whether the model acknowledges missing evidence. A source ID is a pointer you can verify. It does not guarantee that the generated sentence is correct.

## Explain the architecture in class

1. **Ingest.** manual.py opens only data/Jeep_Gladiator_2023_manual.pdf. It uses the PDF bookmarks to select the main body from PDF page 10 through page 372. It drops page headers and navigation, groups body text into column regions, and keeps each chunk within its page. Each chunk contains at most 155 words with up to 30 words of overlap. Illustrations and image-only labels are outside the text index.
2. **Retrieve.** rag.py builds an in-memory TF-IDF index for the quick baseline or a normalized dense index using MiniLM. In dense mode the same encoder represents the query. Cosine similarity ranks the passages and the app returns up to three by default.
3. **Generate.** The selected text, stable passage IDs and question go to the local answering model. Its response contains an answer and citations. The server rejects citation IDs outside the retrieved set and can return insufficient evidence.
4. **Expose tools.** demo.py starts server.py over MCP stdio and discovers search_handbook and ask_handbook. The first shows evidence and the second runs retrieval plus generation.
5. **Evaluate.** eval/test.parquet is the dataset’s original evaluation table. eval/cases.json contains eight distinct questions from that table with newly assigned, hand-checked passage IDs. evaluate.py reports whether any accepted supporting passage appears in the top three (Hit@3) and the reciprocal rank of the first match averaged over the eight questions (MRR@3). A correct page alone does not count if the returned column or chunk misses the supporting instructions.

The lexical baseline found a labelled passage for seven of the eight questions, always at rank one. Android Auto setup illustrates the miss: retrieval returned material about Android Auto, but the checked setup steps were in PDF page 223, column 1. This is a small demonstration set with manually selected acceptable passages. These scores describe retrieval only.

## Three-minute class presentation

1. Open PDF page 45 (printed page 43). Locate **Uconnect Voice Recognition** in the middle column.
2. Start the four-page semantic demo. Run `search How do I activate Uconnect voice recognition?` and show the matching evidence. The same question works in full-manual lexical mode.
3. Run `ask How do I activate Uconnect voice recognition?`. Read the answer, then compare its source ID with the paragraph you opened.
4. Try the wireless-speaker question on PDF page 65. For a missing-answer example, ask about your personal Bluetooth PIN and check how the model responds.
5. Show the full-manual lexical evaluation. Explain that retrieval can find a page about Android Auto yet miss the particular column containing the setup steps.

**Connection to your course slides.** Pages 6–12 of the masterclass describe chunking, using one embedding model for documents and questions, and nearest-neighbor search. Pages 13–15 describe the retrieve-and-generate design. Pages 45–52 discuss evaluation. In this app, `manual.py` prepares chunks, `rag.py` retrieves and generates, `evaluate.py` checks retrieval, and `server.py` adds the MCP interface requested by the mentor.

## Dataset and attribution

- **Hugging Face dataset:** [corvicai/delucionqa](https://huggingface.co/datasets/corvicai/delucionqa). [Original files](https://huggingface.co/datasets/corvicai/delucionqa/tree/main).
- **Knowledge file:** the supplied 2023 Jeep Gladiator owner's manual, with its original notices. SHA-256: d523e0b68bb10c0941ecec9ddf0bc43324ab580f9310da0ae3a69284282c2955.
- **Evaluation file:** the supplied test.parquet, with query, ground_truth and id fields. SHA-256: c468daf4fc79ea73cc69351f3cd948915a232b3781800f00e8cc2d464a4cc483.
- The dataset credits Bosch Research's DelucionQA and RAGBench. The manual controls factual checks. The release's sample responses are evaluation material only.
