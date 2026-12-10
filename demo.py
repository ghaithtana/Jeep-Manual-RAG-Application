"""Small interactive MCP client for the class screen share."""
import argparse
import asyncio
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# The word the user types -> the name of the MCP tool on the server.
TOOLS = {"search": "search_handbook", "ask": "ask_handbook"}


# ==============================================================================
# show()  ->  call ONE MCP tool and print the result
# ------------------------------------------------------------------------------
# IN  : the MCP session, the mode ('search' or 'ask') and the question.
# OUT : text in the terminal: status and answer (for ask), cited IDs, and each
#       passage with its score.
# ==============================================================================
async def show(session, mode, question):
    # KEY LINE - THE MCP CALL: run the chosen tool on the server with the question.
    result = await session.call_tool(TOOLS[mode], {"question": question})
    # The server reported a problem: print it and stop.
    if result.isError:
        print("Tool error:", result.content[0].text)
        return
    # The tool's result as a dictionary.
    data = result.structuredContent or json.loads(result.content[0].text)
    # 'ask' results have an answer: print the status, the answer and the cited passage IDs.
    if "answer" in data:
        print(f"\n{data['status'].replace('_', ' ').upper()} | {data['answer']}")
        if data.get("sources"):
            print("Cited passages:", ", ".join(data["sources"]))
    if not data["passages"]:
        print("No matching passages.")
    # Print every retrieved passage: its ID, its place in the manual and its similarity score.
    for p in data["passages"]:
        print(f"\n[{p['id']}] {p['source']} / {p['section']}  (similarity {p['score']:.3f})")
        print(p["text"])


# ==============================================================================
# main()  ->  the MCP CLIENT for the terminal
# ------------------------------------------------------------------------------
# DOES: starts server.py, connects to it, asks which tools it has, then sends
#       questions to those tools.
# KEY : this file contains no RAG logic. It only talks to the server through
#       MCP.
# ==============================================================================
async def main(mode, question, dense, sample):
    # STEP 1 - How to start the server: run server.py with the same Python. The settings
    # (--sample, --dense, model) are passed as environment variables.
    script = Path(__file__).resolve().with_name("server.py")
    params = StdioServerParameters(command=sys.executable, args=[str(script)],
                                   env={"RAG_SAMPLE": "1" if sample else "0",
                                        "RAG_RETRIEVER": "dense" if dense else "lexical",
                                        "RAG_MODEL": os.environ.get("RAG_MODEL", "qwen2.5:1.5b")})
    # STEP 2 - Start the server and open the MCP connection over stdio.
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=720)) as session:
            # MCP handshake, then KEY LINE: list_tools() asks the server which tools it offers.
            await session.initialize()
            tools = await session.list_tools()
            print("MCP connected |", "4 demo pages" if sample else "full manual body", "|", "MiniLM" if dense else "TF-IDF", "|", ", ".join(t.name for t in tools.tools), flush=True)
            # STEP 3a - A question was given on the command line: answer it once and exit.
            if mode:
                await show(session, mode, question)
                return
            print("Type 'search' or 'ask' followed by your question. Type 'quit' to exit.")
            # STEP 3b - Otherwise keep reading commands until the user types quit.
            while True:
                try:
                    line = await asyncio.to_thread(input, "\njeep> ")
                except EOFError:
                    return
                if line.strip().lower() in ("quit", "exit"):
                    return
                # Split 'ask How do I ...' into the command ('ask') and the question.
                action, _, query = line.strip().partition(" ")
                if action.lower() in TOOLS and query.strip():
                    await show(session, action.lower(), query)
                else:
                    print("Example: ask How do I activate Uconnect voice recognition?")


# Read the command-line options (--sample, --dense, and an optional mode + question), then
# run main().
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use four demo pages for a fast first run")
    parser.add_argument("--dense", action="store_true", help="Search with local MiniLM embeddings")
    parser.add_argument("mode", choices=TOOLS, nargs="?")
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    if args.mode and not (args.question or "").strip():
        parser.error("Put the question in quotes after the mode.")
    asyncio.run(main(args.mode, args.question, args.dense, args.sample))
