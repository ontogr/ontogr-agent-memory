"""Validation shared by the list methods of the public namespaces."""

from ontogr_mem.errors import InvalidRequestError


class ListQueryValidator:
    """Check the paging, ordering and modality arguments accepted by lists."""

    def validate_list(
        self,
        *,
        page_size: int,
        order_by: str | None = None,
        order: str | None = None,
        allowed_orders: frozenset[str] | None = None,
        entity_name: str = "",
        modality: str | None = None,
        allowed_modalities: frozenset[str] | None = None,
    ) -> None:
        """Reject list arguments that the memory store cannot apply.

        Args:
            page_size: Maximum number of records in a page, from 1 to 100.
            order_by: Requested sort field, checked when allowed orders are given.
            order: Sort direction, either asc or desc.
            allowed_orders: Sort fields supported by the namespace.
            entity_name: Name used in an unsupported sort field message.
            modality: Requested claim modality, when the list accepts one.
            allowed_modalities: Modalities supported by the claim list.

        Raises:
            InvalidRequestError: An argument is outside the accepted values.
        """
        if allowed_orders is not None and order_by not in allowed_orders:
            raise InvalidRequestError(
                f"Unsupported order_by for {entity_name}.", "order_by"
            )
        if order is not None and order not in ("asc", "desc"):
            raise InvalidRequestError("Order must be asc or desc.", "order")
        if (
            modality is not None
            and allowed_modalities is not None
            and modality not in allowed_modalities
        ):
            raise InvalidRequestError("Unsupported claim modality.", "modality")
        if not 1 <= page_size <= 100:
            raise InvalidRequestError(
                "Page size must be between 1 and 100.", "page_size"
            )
