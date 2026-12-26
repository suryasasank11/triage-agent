import asyncio
import json
from pathlib import Path
import shutil
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parents[1] / "mcp_server" / "server.py"


def test_search_kb_returns_json_with_query_independent_passage_ids(tmp_path):
    server = tmp_path / "mcp_server" / "server.py"
    server.parent.mkdir()
    shutil.copyfile(SERVER, server)
    kb = tmp_path / "data" / "kb"
    kb.mkdir(parents=True)
    (kb / "sample_policy.md").write_text(
        "Warranty warranty exchange.\n\nExchange exchange warranty.\n", encoding="utf-8",
    )

    async def search():
        options = StdioServerParameters(command=sys.executable, args=[str(server)])
        async with stdio_client(options) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                results = []
                for query in ("warranty", "exchange", "unmatched"):
                    response = await session.call_tool("search_kb", {"query": query})
                    assert not response.isError
                    assert len(response.content) == 1 and response.content[0].type == "text"
                    results.append(json.loads(response.content[0].text))
                return results

    warranty, exchange, unmatched = asyncio.run(search())
    assert warranty == [
        {"id": "sample_policy#1", "text": "Warranty warranty exchange."},
        {"id": "sample_policy#2", "text": "Exchange exchange warranty."},
    ]
    assert exchange == warranty[::-1]
    assert unmatched == []
