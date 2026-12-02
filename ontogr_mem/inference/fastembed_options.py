"""Validation of the FastEmbed options that choose an execution provider."""

from typing import Any

from ontogr_mem._extras import import_extra
from ontogr_mem.errors import ConfigurationError


_CPU_PROVIDER = "CPUExecutionProvider"
_CUDA_PROVIDER = "CUDAExecutionProvider"
_SUPPORTED_PROVIDERS = frozenset({_CPU_PROVIDER, _CUDA_PROVIDER})


def prepare_execution_options(options: dict[str, Any], *, model_name: str) -> bool:
    """Validate the provider options in place and report whether CUDA is requested.

    With neither ``cuda`` nor ``providers`` set, the CPU provider is selected. The
    ``providers`` entry is converted to the native form that FastEmbed accepts.

    Args:
        options: FastEmbed constructor options. Modified in place.
        model_name: Model the options are for. Potion models run only on CPU.

    Returns:
        True when the options select the CUDA execution provider.

    Raises:
        ConfigurationError: If an option is malformed or the options conflict.
    """
    if options.get("lazy_load", False) is not False:
        raise ConfigurationError(
            "FastEmbed lazy_load is not supported; omit it or set it to false."
        )
    cuda = options.get("cuda")
    if cuda is not None and type(cuda) is not bool:
        raise ConfigurationError("FastEmbed cuda must be true, false, or null.")

    provider_names = _normalize_providers(options)
    requests_cuda = cuda is True or _CUDA_PROVIDER in provider_names
    if provider_names and cuda is not None:
        if cuda is True:
            raise ConfigurationError(
                "FastEmbed cuda and providers are mutually exclusive."
            )
        if (_CUDA_PROVIDER in provider_names) is not cuda:
            raise ConfigurationError("FastEmbed cuda and providers settings conflict.")

    if cuda is None and not provider_names:
        options["providers"] = [_CPU_PROVIDER]
        requests_cuda = False
    options.setdefault("lazy_load", False)

    if requests_cuda and model_name.casefold().startswith("minishlab/potion-"):
        raise ConfigurationError("FastEmbed Potion models run on CPU only.")
    if requests_cuda:
        _ensure_cuda_available()
    return requests_cuda


def _normalize_providers(options: dict[str, Any]) -> list[str]:
    """Check the providers list and return the provider names in their order."""
    provider_option = options.get("providers")
    if provider_option is None:
        return []
    if not isinstance(provider_option, list) or not provider_option:
        raise ConfigurationError("FastEmbed providers must be a non-empty list.")

    provider_names: list[str] = []
    native_providers: list[str | tuple[str, dict[str, Any]]] = []
    for provider in provider_option:
        if isinstance(provider, str):
            provider_name = provider
            native_provider: str | tuple[str, dict[str, Any]] = provider
        elif (
            isinstance(provider, list)
            and len(provider) == 2
            and isinstance(provider[0], str)
            and isinstance(provider[1], dict)
        ):
            provider_name = provider[0]
            native_provider = (provider_name, provider[1])
        else:
            raise ConfigurationError(
                "FastEmbed providers entries must be a provider name or a "
                "[name, options] pair."
            )
        if provider_name not in _SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                "FastEmbed execution provider is not supported; use "
                "CPUExecutionProvider or CUDAExecutionProvider."
            )
        provider_names.append(provider_name)
        native_providers.append(native_provider)

    if _CUDA_PROVIDER in provider_names and provider_names[0] != _CUDA_PROVIDER:
        raise ConfigurationError(
            "CUDAExecutionProvider must be first in the FastEmbed providers list."
        )
    options["providers"] = native_providers
    return provider_names


def _ensure_cuda_available() -> None:
    """Raise unless ONNX Runtime reports the CUDA execution provider."""
    onnxruntime = import_extra("onnxruntime", "fastembed")
    if _CUDA_PROVIDER not in onnxruntime.get_available_providers():
        raise ConfigurationError(
            "CUDAExecutionProvider is not available; install a CUDA-capable FastEmbed "
            "runtime."
        )
