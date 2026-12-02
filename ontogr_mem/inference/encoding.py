"""Input prefixes that embedding models expect for queries and stored passages."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class EncodingProfile:
    """Text prefixes that one model expects before queries and passages.

    Attributes:
        query_prefix: Added to each search query before it is embedded.
        document_prefix: Added to each stored passage before it is embedded.
    """

    query_prefix: str = ""
    document_prefix: str = ""


_QWEN_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer "
    "the query\nQuery:"
)

_PROFILES: Mapping[str, EncodingProfile] = MappingProxyType(
    {
        "nomic-ai/nomic-embed-text-v1.5": EncodingProfile(
            query_prefix="search_query: ",
            document_prefix="search_document: ",
        ),
        "nomic-ai/nomic-embed-text-v1.5-Q": EncodingProfile(
            query_prefix="search_query: ",
            document_prefix="search_document: ",
        ),
        "intfloat/multilingual-e5-large": EncodingProfile(
            query_prefix="query: ",
            document_prefix="passage: ",
        ),
        "Qwen/Qwen3-Embedding-0.6B": EncodingProfile(query_prefix=_QWEN_QUERY_PREFIX),
        "Qwen/Qwen3-Embedding-0.6B-Q": EncodingProfile(query_prefix=_QWEN_QUERY_PREFIX),
        "google/embeddinggemma-300m": EncodingProfile(
            query_prefix="task: search result | query: ",
            document_prefix="title: none | text: ",
        ),
    }
)
_PROFILES_BY_CASEFOLD: Mapping[str, EncodingProfile] = MappingProxyType(
    {name.casefold(): profile for name, profile in _PROFILES.items()}
)
_NO_PREFIXES = EncodingProfile()


def encoding_profile(model_name: str) -> EncodingProfile:
    """Return the input prefixes for a model, matched without case sensitivity.

    Models without a profile get empty prefixes, so their text reaches FastEmbed
    unchanged and FastEmbed applies its own task handling.

    Args:
        model_name: Model name as FastEmbed reports or accepts it.

    Returns:
        The profile for the model, or an empty profile when none is listed.
    """
    return _PROFILES_BY_CASEFOLD.get(model_name.casefold(), _NO_PREFIXES)
