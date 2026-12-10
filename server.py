"""MCP server. Use demo.py to connect to it from the terminal."""
import logging
from functools import lru_cache
from mcp.server.fastmcp import FastMCP
from rag import PassageIndex, ask

# ==============================================================================
# THE MCP SERVER  ->  offers the RAG functions as two tools
# ------------------------------------------------------------------------------
# WHAT: FastMCP (from the official MCP library) handles the MCP protocol. This
#       file only says WHICH functions are tools.
# NOTE: there is no RAG logic here. The real work is in rag.py.
# ==============================================================================
server = FastMCP("2023 Jeep Gladiator manual", log_level="WARNING")


# index() -> build the PassageIndex on the FIRST tool call, then reuse it. lru_cache
# remembers the result, so the manual is read and indexed only once.
@lru_cache(maxsize=1)
def index():
    """Build the index on first use so MCP discovery is immediate."""
    return PassageIndex()


# TOOL 1 - search_handbook: RETRIEVAL ONLY. Returns the best passages; no language model
# is used. KEY LINE: @server.tool() is what publishes a normal Python function as an MCP
# tool.
@server.tool()
def search_handbook(question: str, k: int = 3) -> dict:
    """Return up to k relevant handbook passages, with filename, section and similarity."""
    return {"passages": index().search(question, k)}


# TOOL 2 - ask_handbook: FULL RAG. Retrieves passages, then the model writes an answer
# with its sources. It simply calls ask() in rag.py.
@server.tool()
def ask_handbook(question: str) -> dict:
    """Retrieve evidence and use a local language model to answer with source IDs."""
    return ask(index(), question)


# Start the server. 'stdio' means the client talks to it through standard input and
# output.
if __name__ == "__main__":
    logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)
    server.run(transport="stdio")
