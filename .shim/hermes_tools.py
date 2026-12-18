"""Hermes hermes_tools shim for unattended cron (execute_code is blocked).

update.py does `from hermes_tools import web_extract` and calls
`web_extract(batch, char_limit=30000)` expecting the same dict contract as the
execute_code RPC stub: {"results": [{"url", "title", "content", "error"}, ...]}.
"""
import asyncio
import json


def web_extract(urls, char_limit=None):
    from tools.web_tools import web_extract_tool
    raw = asyncio.run(web_extract_tool(list(urls), char_limit=char_limit))
    return json.loads(raw, strict=False)
