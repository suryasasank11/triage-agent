"""Local MCP setup shared by the regression and comparison evaluators."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from scripts.seed_db import seed_database

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-haiku-4-5-20251001"
RUNS = ROOT / "eval" / ".runs"


@asynccontextmanager
async def eval_tools(db_path: Path, *, interceptors=None):
    seed_database(db_path)
    client = MultiServerMCPClient({
        "harbor": {
            "command": sys.executable,
            "args": [str(ROOT / "mcp_server" / "server.py")],
            "transport": "stdio",
            "env": {"HARBOR_TRIAGE_DB": str(db_path.resolve())},
        },
    })
    async with client.session("harbor") as session:
        yield await load_mcp_tools(session, tool_interceptors=interceptors)
