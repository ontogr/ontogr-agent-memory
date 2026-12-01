"""Store graphs, their state, writer leases and settings."""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal

from ontogr_mem.errors import AlreadyExistsError
from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class GraphRepository(Repository):
    """Read and write graph metadata and per-graph state."""

    _GRAPH_ORDER: ClassVar[dict[str, str]] = {
        field: field for field in ("created_at", "graph_id", "name")
    }

    def insert_graph(self, tenant: str, graph: Graph) -> Graph:
        """Insert a graph with a unique developer identifier in its tenant."""
        inserted = self._connection.execute(
            """
            INSERT INTO graphs (
                tenant, uuid, graph_id, type, name, description, time_zone,
                user_uuid, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant, graph_id) DO NOTHING
            """,
            (
                tenant,
                graph.uuid,
                graph.graph_id,
                graph.type,
                graph.name,
                graph.description,
                graph.time_zone,
                graph.user_uuid,
                TimestampCodec.encode(graph.created_at),
                TimestampCodec.encode(graph.updated_at),
            ),
        )
        if not inserted.rowcount:
            raise AlreadyExistsError("This graph ID already exists.", "graph_id")
        return graph

    def all_graph_keys(self) -> list[GraphKey]:
        """Return active graph identifiers for cross-tenant services."""
        rows = self._connection.execute(
            "SELECT tenant, uuid FROM graphs WHERE status = 'active' "
            "ORDER BY tenant, uuid"
        ).fetchall()
        return [GraphKey(row["tenant"], row["uuid"]) for row in rows]

    def get_graph(self, tenant: str, uuid: str) -> Graph | None:
        """Return the tenant's graph with this UUID."""
        return self._one(
            self._graph,
            "SELECT * FROM graphs WHERE tenant = ? AND uuid = ?",
            tenant,
            uuid,
        )

    def find_graph_by_graph_id(self, tenant: str, graph_id: str) -> Graph | None:
        """Return the tenant's graph with this developer identifier."""
        return self._one(
            self._graph,
            "SELECT * FROM graphs WHERE tenant = ? AND graph_id = ?",
            tenant,
            graph_id,
        )

    def graph_is_deleting(self, tenant: str, uuid: str) -> bool:
        """Report whether a graph is deleting or no longer present."""
        row = self._connection.execute(
            "SELECT status FROM graphs WHERE tenant=? AND uuid=?", (tenant, uuid)
        ).fetchone()
        return row is None or row["status"] == "deleting"

    def list_graphs(
        self,
        tenant: str,
        *,
        search: str | None,
        order_by: str,
        order: Literal["asc", "desc"],
        page_size: int,
        cursor: str | None,
    ) -> Page[Graph]:
        """List matching standalone and user graphs."""
        terms = ["tenant = ?", "status = 'active'"]
        values = [tenant]
        if search:
            terms.append(
                f"({self._dialect.ascii_like('graph_id')} OR "
                f"{self._dialect.ascii_like('name')})"
            )
            values.extend([self._search_pattern(search)] * 2)
        return self._page(
            self._graph,
            "graphs",
            terms,
            values,
            column=self._GRAPH_ORDER[order_by],
            order=order,
            page_size=page_size,
            cursor=cursor,
        )

    def update_graph(self, tenant: str, graph: Graph) -> Graph:
        """Save editable graph details."""
        self._connection.execute(
            """
            UPDATE graphs SET name = ?, description = ?, time_zone = ?, updated_at = ?
            WHERE tenant = ? AND uuid = ?
            """,
            (
                graph.name,
                graph.description,
                graph.time_zone,
                TimestampCodec.encode(graph.updated_at),
                tenant,
                graph.uuid,
            ),
        )
        return graph

    def acquire_writer(self, graph_uuid: str, owner: str, ttl: float) -> int | None:
        """Take the graph's writer lease and return a new fencing token."""
        clock, clock_values = self._dialect.lease_clock(datetime.now(UTC).timestamp())
        row = self._connection.execute(
            f"""
            INSERT INTO graph_state
                (graph_uuid, writer_owner, writer_until, writer_fence)
            VALUES (?, ?, {clock} + ?, 1)
            ON CONFLICT (graph_uuid) DO UPDATE SET
                writer_owner = excluded.writer_owner,
                writer_until = excluded.writer_until,
                writer_fence = graph_state.writer_fence + 1
            WHERE graph_state.writer_owner IS NULL
                OR graph_state.writer_until <= {clock}
            RETURNING writer_fence
            """,
            (graph_uuid, owner, *clock_values, ttl, *clock_values),
        ).fetchone()
        return int(row["writer_fence"]) if row else None

    def release_writer(self, graph_uuid: str, owner: str, fence: int) -> None:
        """Release a writer lease only when its owner and fencing token still match."""
        self._connection.execute(
            """
            UPDATE graph_state SET writer_owner = NULL, writer_until = NULL
            WHERE graph_uuid = ? AND writer_owner = ? AND writer_fence = ?
            """,
            (graph_uuid, owner, fence),
        )

    def renew_writer(
        self, graph_uuid: str, owner: str, *, fence: int, ttl: float
    ) -> bool:
        """Extend the lease only while its owner and fencing token are current."""
        clock, clock_values = self._dialect.lease_clock(datetime.now(UTC).timestamp())
        changed = self._connection.execute(
            f"UPDATE graph_state SET writer_until = {clock} + ? WHERE graph_uuid = ? "
            f"AND writer_owner = ? AND writer_fence = ? AND writer_until > {clock}",
            (*clock_values, ttl, graph_uuid, owner, fence, *clock_values),
        )
        return changed.rowcount == 1

    def writer_is_current(self, graph_uuid: str, owner: str, fence: int) -> bool:
        """Check lease ownership and expiry inside the caller's transaction."""
        clock, clock_values = self._dialect.lease_clock(datetime.now(UTC).timestamp())
        row = self._connection.execute(
            f"SELECT 1 FROM graph_state WHERE graph_uuid = ? AND writer_owner = ? "
            f"AND writer_fence = ? AND writer_until > {clock}",
            (graph_uuid, owner, fence, *clock_values),
        ).fetchone()
        return row is not None

    def graph_version(self, graph_uuid: str) -> int:
        """Return the memory store version of a graph, with zero for a new graph."""
        row = self._connection.execute(
            "SELECT version FROM graph_state WHERE graph_uuid = ?", (graph_uuid,)
        ).fetchone()
        return int(row["version"]) if row else 0

    def bump_graph_version(self, graph_uuid: str) -> int:
        """Advance a graph's version and return the committed value."""
        row = self._connection.execute(
            """
            INSERT INTO graph_state (graph_uuid, version) VALUES (?, 1)
            ON CONFLICT (graph_uuid) DO UPDATE SET
                version = graph_state.version + 1
            RETURNING version
            """,
            (graph_uuid,),
        ).fetchone()
        return int(row["version"])

    def get_graph_embedding(
        self, tenant: str, graph_uuid: str
    ) -> GraphEmbedding | None:
        """Return the embedding identity registered for a graph, if any."""
        row = self._connection.execute(
            """
            SELECT embedding_model, embedding_dimensions FROM graphs
            WHERE tenant = ? AND uuid = ?
            """,
            (tenant, graph_uuid),
        ).fetchone()
        if row is None or row["embedding_model"] is None:
            return None
        return GraphEmbedding(
            model=row["embedding_model"], dimensions=row["embedding_dimensions"]
        )

    def set_graph_embedding(
        self, tenant: str, graph_uuid: str, embedding: GraphEmbedding
    ) -> GraphEmbedding:
        """Register a graph's embedding identity; the first write wins."""
        self._connection.execute(
            """
            UPDATE graphs SET embedding_model = ?, embedding_dimensions = ?
            WHERE tenant = ? AND uuid = ? AND embedding_model IS NULL
            """,
            (embedding.model, embedding.dimensions, tenant, graph_uuid),
        )
        return self.get_graph_embedding(tenant, graph_uuid) or embedding

    def get_setting(
        self, tenant: str, graph_uuid: str, kind: str
    ) -> dict[str, Any] | None:
        """Return the payload of a tenant or graph setting, if present."""
        row = self._connection.execute(
            """
            SELECT payload FROM settings
            WHERE tenant = ? AND graph_uuid = ? AND kind = ?
            """,
            (tenant, graph_uuid, kind),
        ).fetchone()
        return JsonCodec.load(row["payload"]) if row else None

    def put_setting(
        self, tenant: str, graph_uuid: str, kind: str, payload: dict[str, Any]
    ) -> None:
        """Store or replace a tenant or graph setting."""
        self._insert(
            "settings",
            ("tenant", "graph_uuid", "kind", "payload"),
            {
                "tenant": tenant,
                "graph_uuid": graph_uuid,
                "kind": kind,
                "payload": JsonCodec.dump(payload),
            },
            conflict_columns=("tenant", "graph_uuid", "kind"),
            update_columns=("payload",),
        )

    def delete_setting(self, tenant: str, graph_uuid: str, kind: str) -> None:
        """Remove a tenant or graph setting when it exists."""
        self._connection.execute(
            """
            DELETE FROM settings
            WHERE tenant = ? AND graph_uuid = ? AND kind = ?
            """,
            (tenant, graph_uuid, kind),
        )

    def _graph(self, values: Mapping[str, Any]) -> Graph:
        return self._record(Graph, values)
