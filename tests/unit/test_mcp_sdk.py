from __future__ import annotations


def test_official_mcp_package_importable():
    import mcp
    from mcp.server.mcpserver import MCPServer

    from expro.server import app

    assert isinstance(app, MCPServer)
    assert app.name == "expro"
    assert getattr(mcp, "__file__", None)
