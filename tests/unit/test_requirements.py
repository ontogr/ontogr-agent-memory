"""Requirement checks for optional runtime features."""

from ontogr_mem.requirements import check_requirements
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import parse_graph_url, parse_state_url


class TestCheckRequirements:
    """Reports extras needed by a command."""

    def test_collects_backend_embedding_and_mcp_requirements(self):
        """The report lists the required extras in a stable order."""
        report = check_requirements(
            graph=parse_graph_url("redis://127.0.0.1:6379"),
            state=parse_state_url("postgresql://user:pass@127.0.0.1/db"),
            embedding=MemorySettings(_env_file=None, embedding_provider="fastembed"),
            mcp=True,
        )

        assert report.required == ("falkordb", "postgres", "fastembed", "mcp")
