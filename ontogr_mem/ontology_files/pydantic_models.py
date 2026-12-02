"""Read ontology declarations from Pydantic model classes."""

import inspect
import types
from collections.abc import Sequence
from typing import Annotated, ForwardRef, Union, get_args, get_origin

from pydantic import BaseModel

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.ontology_files.mapping import (
    EntityDeclaration,
    OntologyDeclaration,
    PatternDeclaration,
    RelationDeclaration,
)


_CONTAINERS = {list, set, frozenset, tuple, Sequence}


def _has_unresolved_annotation(annotation: object) -> bool:
    return isinstance(annotation, ForwardRef) or any(
        _has_unresolved_annotation(argument) for argument in get_args(annotation)
    )


def _targets(annotation: object, classes: set[type[BaseModel]]) -> set[str]:
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return _targets(arguments[0], classes)
    if origin in _CONTAINERS or origin in (Union, types.UnionType):
        return set().union(*(_targets(argument, classes) for argument in arguments))
    if isinstance(annotation, type) and annotation in classes:
        return {annotation.__name__}
    return set()


def declaration_from_models(
    models: Sequence[type[BaseModel]],
) -> OntologyDeclaration:
    """Build a declaration from Pydantic classes and their typed fields.

    Each class becomes an entity type whose parent is the first listed base class.
    Each field that refers to a listed class becomes a `many` relation from the
    class to that class, and fields with the same name share one relation.

    Raises:
        ConfigurationError: A class is not a Pydantic model, or a field annotation
            cannot be resolved.
    """
    if not models:
        raise ConfigurationError("no model classes given", "ontology")
    for model in models:
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise ConfigurationError("not a Pydantic model class", "ontology")
    listed = set(models)
    entities = [
        EntityDeclaration(
            label=model.__name__,
            description=inspect.cleandoc(model.__dict__.get("__doc__") or ""),
            parent=next(
                (parent.__name__ for parent in model.__mro__[1:] if parent in listed),
                None,
            ),
        )
        for model in models
    ]
    relations: dict[str, RelationDeclaration] = {}
    for model in models:
        parent = next((base for base in model.__mro__[1:] if base in listed), None)
        inherited = (
            parent.model_fields
            if parent is not None and issubclass(parent, BaseModel)
            else {}
        )
        for name, field in model.model_fields.items():
            if _has_unresolved_annotation(field.annotation):
                raise ConfigurationError(
                    "unresolved model field annotation",
                    f"{model.__name__}.{name}",
                )
            targets = _targets(field.annotation, listed)
            if name in inherited and targets == _targets(
                inherited[name].annotation, listed
            ):
                continue
            if not targets:
                continue
            label = name.upper()
            patterns = [
                PatternDeclaration(source=model.__name__, target=target)
                for target in sorted(targets)
            ]
            relation = relations.get(label)
            if relation is None:
                relations[label] = RelationDeclaration(
                    label=label,
                    description=field.description or "",
                    patterns=patterns,
                )
                continue
            existing = {(item.source, item.target) for item in relation.patterns}
            relation.patterns.extend(
                pattern
                for pattern in patterns
                if (pattern.source, pattern.target) not in existing
            )
            if not relation.description and field.description:
                relation.description = field.description
    return OntologyDeclaration(entities=entities, relations=list(relations.values()))
