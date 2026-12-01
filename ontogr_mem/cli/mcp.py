"""Run the stdio MCP front for the shared memory server."""

from ontogr_mem._extras import import_extra
from ontogr_mem.mcp_server.instructions import INSTRUCTIONS
from ontogr_mem.mcp_server.settings import McpSettings
from ontogr_mem.settings import MemorySettings


async def run_mcp() -> None:
    """Forward the host's stdio MCP connection to the shared server."""
    import_extra("fastmcp", "mcp")

    from fastmcp import Client  # noqa: PLC0415
    from fastmcp.client.transports import StreamableHttpTransport  # noqa: PLC0415
    from fastmcp.server.server import create_proxy  # noqa: PLC0415

    from ontogr_mem.server.entry import ensure_server  # noqa: PLC0415

    settings = McpSettings()
    memory_settings = MemorySettings()
    graph_url = memory_settings.graph_url
    state_url = memory_settings.state_url

    endpoint = await ensure_server(graph_url=graph_url, state_url=state_url)
    headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
    if settings.tenant:
        headers["X-Memory-Tenant"] = settings.tenant

    transport = StreamableHttpTransport(f"{endpoint.url}/mcp", headers=headers)
    proxy = create_proxy(Client(transport), instructions=INSTRUCTIONS)
    await proxy.run_async(transport="stdio", show_banner=False)
