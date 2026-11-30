"""Share connection-bound helpers across relational repositories."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from ontogr_mem.models.common import Page
from ontogr_mem.relational_store.sql.codecs import (
    CursorCodec,
    JsonCodec,
    TimestampCodec,
)
from ontogr_mem.relational_store.sql.dialect import SqlDialect


Record = TypeVar("Record")


class Repository:
    """Hold the connection and the insert, decode and paging helpers."""

    def __init__(self, connection: Any, dialect: SqlDialect) -> None:
        """Bind the repository to a connection inside an open transaction."""
        self._connection = connection
        self._dialect = dialect

    def _insert(
        self,
        table: str,
        columns: Sequence[str],
        values: Mapping[str, Any],
        *,
        conflict_columns: Sequence[str] = (),
        update_columns: Sequence[str] = (),
    ) -> None:
        """Insert a row, optionally resolving a conflict by update or by skip."""
        marks = ", ".join(self._dialect.placeholder for _ in columns)
        statement = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})"
        if conflict_columns:
            target = ", ".join(conflict_columns)
            if update_columns:
                assignments = ", ".join(
                    f"{column} = excluded.{column}" for column in update_columns
                )
                statement += f" ON CONFLICT ({target}) DO UPDATE SET {assignments}"
            else:
                statement += f" ON CONFLICT ({target}) DO NOTHING"
        self._connection.execute(statement, tuple(values[column] for column in columns))

    def _one(
        self,
        decode: Callable[[Mapping[str, Any]], Record],
        query: str,
        *values: Any,
    ) -> Record | None:
        row = self._connection.execute(query, values).fetchone()
        return decode(row) if row else None

    def _page(
        self,
        decode: Callable[[Mapping[str, Any]], Record],
        table: str,
        terms: list[str],
        values: list[Any],
        *,
        column: str,
        order: Literal["asc", "desc"],
        page_size: int,
        cursor: str | None,
    ) -> Page[Record]:
        """Count matching rows, then seek forward from an opaque cursor."""
        filters = " AND ".join(terms)
        total = self._connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {filters}", values
        ).fetchone()[0]
        parameters: list[Any] = list(values)
        sort_value = self._dialect.text_order(f"COALESCE({column}, '')")
        sort_uuid = self._dialect.text_order("uuid")
        presence = f"CASE WHEN {column} IS NULL THEN 0 ELSE 1 END"
        sort = f"({presence}), {sort_value}, {sort_uuid}"
        if cursor is not None:
            comparison = ">" if order == "asc" else "<"
            filters += f" AND ({sort}) {comparison} (?, ?, ?)"
            parameters.extend(CursorCodec.decode(cursor))
        direction = "ASC" if order == "asc" else "DESC"
        ordered_columns = ", ".join(
            f"{field} {direction}" for field in (f"({presence})", sort_value, sort_uuid)
        )
        rows = self._connection.execute(
            f"SELECT * FROM {table} WHERE {filters} ORDER BY {ordered_columns} LIMIT ?",
            (*parameters, page_size + 1),
        ).fetchall()
        next_cursor = None
        if len(rows) > page_size:
            last = rows[page_size - 1]
            next_cursor = CursorCodec.encode(last[column], last["uuid"])
        return Page[Record](
            items=[decode(row) for row in rows[:page_size]],
            next_cursor=next_cursor,
            total_size=total,
        )

    def _record(
        self,
        model: type[Record],
        values: Mapping[str, Any],
        *,
        json_fields: tuple[str, ...] = (),
        time_fields: tuple[str, ...] = (),
        bool_fields: tuple[str, ...] = (),
    ) -> Record:
        """Build a typed record from column values, decoding stored field types."""
        decoded = dict(values)
        for field in json_fields:
            decoded[field] = JsonCodec.load(decoded.get(field))
        for field in time_fields:
            decoded[field] = TimestampCodec.decode(decoded.get(field))
        for field in bool_fields:
            if decoded.get(field) is not None:
                decoded[field] = bool(decoded[field])
        if issubclass(model, BaseModel):
            return model.model_validate(decoded)
        return model(**decoded)

    @staticmethod
    def _search_pattern(search: str) -> str:
        """Escape SQL wildcard characters in a substring search."""
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{escaped}%"
