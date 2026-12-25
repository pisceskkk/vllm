# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve sharded attention vs. per-layer KV gather before worker startup."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Literal, cast, get_args

from vllm import envs
from vllm.config.kv_transfer import KVCacheAccess
from vllm.config.parallel import DCPCommBackend, DCPPolicy
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.v1.kv_cache_interface import KVCacheGroup

logger = init_logger(__name__)
DCPMode = Literal["disabled", "native", "gather"]
GatherProtocol = Literal["mla", "dsa", "deepseek_v4"]

_V4 = ("DeepseekV4ForCausalLM", "DeepseekV4ForConditionalGeneration")


def resolve_dcp_mode(
    config: VllmConfig,
    *,
    explicit_comm: DCPCommBackend | None,
    explicit_q_replicate: bool | None,
) -> DCPMode:
    pc = config.parallel_config
    policy = pc.dcp_policy
    if policy not in get_args(DCPPolicy):
        raise ValueError(f"Unknown --dcp-policy {policy!r}")
    if pc.dcp_gather is not None:
        legacy: DCPPolicy = "gather" if pc.dcp_gather else "native"
        if policy not in ("auto", legacy):
            flag = "--dcp-gather" if pc.dcp_gather else "--no-dcp-gather"
            raise ValueError(f"{flag} conflicts with --dcp-policy={policy}")
        policy = legacy
    if pc.decode_context_parallel_size == 1:
        return "disabled"

    model = config.model_config
    if model is None:
        if policy == "gather":
            raise ValueError("DCP gather requires a model")
        return "native"
    if (
        model.architecture == "DeepseekV41ForCausalLM"
        or getattr(model.hf_text_config, "model_type", None) == "deepseek_v41"
    ):
        raise ValueError("DeepSeek-V4.1 manages its own KV caches and requires DCP=1")
    if model.is_attention_free:
        raise ValueError("DCP requires decoder attention with a KV cache")

    native_reason = None
    if policy != "gather":
        native_reason = _native_unsupported_reason(config)
        if native_reason is None:
            return "native"
        if policy == "native":
            raise ValueError(
                f"Native DCP unavailable for {model.architecture}: {native_reason}"
            )

    protocol = _gather_protocol(model)
    reason = (
        "model has no supported KV gather protocol"
        if protocol is None
        else _gather_unsupported_reason(
            config,
            protocol,
            explicit_comm=explicit_comm,
            explicit_q_replicate=explicit_q_replicate,
        )
    )
    if reason:
        native = f"Native DCP unavailable: {native_reason}. " if native_reason else ""
        raise ValueError(
            f"{native}DCP gather unavailable for {model.architecture}: {reason}"
        )
    if native_reason and not config.cache_config.enable_extensible_kv_cache:
        logger.warning(
            "Native DCP unavailable for %s (%s). Falling back to KV gather for "
            "DCP=%d. Per-layer peer transfers and scratch memory can reduce "
            "throughput and increase latency. Full CUDA graphs use PIECEWISE.",
            model.architecture,
            native_reason,
            pc.decode_context_parallel_size,
        )
    return "gather"


def _gather_protocol(model: ModelConfig) -> GatherProtocol | None:
    # Each decoder index must bracket one complete interval of KV accesses.
    # LongCat has two independent attention modules at the same index.
    if (
        not model.use_mla
        or model.model_class_overrides
        or model.runner_type != "generate"
    ):
        return None
    hf = model.hf_text_config
    arch = model.architecture
    # A plugin can replace the built-in implementation under the same name.
    registered = model.registry.models.get(arch)
    module = getattr(registered, "module_name", None)
    if arch in _V4:
        if (
            module == "vllm.models.deepseek_v4"
            and hf.model_type == "deepseek_v4"
            and any(hf.compress_rates.get(kind, 0) > 1 for kind in hf.layer_types)
        ):
            return "deepseek_v4"
        return None
    if (
        model.is_hybrid
        or model.get_sliding_window()
        or model.rswa_window
        or getattr(hf, "num_kv_shared_layers", 0)
    ):
        return None
    if (
        module == "vllm.model_executor.models.deepseek_v2"
        and arch in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")
        and not hasattr(hf, "index_topk")
    ):
        return "mla"
    if (
        module == "vllm.models.deepseek_v32"
        and arch in ("DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM")
        and getattr(hf, "index_topk", None)
    ):
        return "dsa"
    return None


def _native_unsupported_reason(config: VllmConfig) -> str | None:
    model = config.model_config
    assert model is not None
    if model.architecture in _V4:
        return "compressed and sliding-window caches require gather"
    protocol = _gather_protocol(model)
    # Other models retain their own per-layer native backend selection.
    if protocol is None:
        return None
    try:
        _check_attention_backends(config, use_dcp=True)
    except ValueError as error:
        if isinstance(error.__cause__, (ImportError, OSError)):
            raise
        return str(error)
    return None


def _gather_unsupported_reason(
    config: VllmConfig,
    protocol: GatherProtocol,
    *,
    explicit_comm: DCPCommBackend | None,
    explicit_q_replicate: bool | None,
) -> str | None:
    from vllm.platforms import current_platform

    pc = config.parallel_config
    model = config.model_config
    assert model is not None
    cache = config.cache_config
    if (
        explicit_comm not in (None, "ag_rs")
        or explicit_q_replicate
        or envs.VLLM_DCP_Q_REPLICATE
    ):
        return "native --dcp-comm-backend or --dcp-q-replicate requested"
    if (
        pc.distributed_executor_backend not in ("mp", "ray")
        or pc.worker_cls not in ("auto", "vllm.v1.worker.gpu_worker.Worker")
        or pc.worker_extension_cls
        or config.is_mm_encoder_only
    ):
        return "requires the GPU worker with the mp or ray executor"
    if pc.use_ubatching or pc.enable_elastic_ep or model.enable_sleep_mode:
        return "incompatible with ubatching, elastic EP or sleep mode"
    if cache.kv_cache_host_pinned or config.attention_config.hisparse_config:
        return "incompatible with host-pinned KV or HiSparse"
    attention = config.attention_config
    if any(
        backend is not None and backend.is_overridden()
        for backend in (attention.backend, *attention.backend_per_kind.values())
    ):
        return "custom attention backends lack a verified KV gather protocol"
    if (
        cache.kv_cache_dtype_skip_layers
        or cache.sliding_window_cache_dtype
        or cache.kv_sharing_fast_prefill
        or config.kernel_config.monokernel
    ):
        return "unsupported per-layer cache layout, KV sharing or specialized decode"
    if pc.prefill_context_parallel_size > 1 and protocol == "deepseek_v4":
        return "DeepSeek-V4 gather requires PCP=1"
    transfer = config.kv_transfer_config
    if transfer and transfer.is_kv_transfer_instance:
        allowed = {"NixlConnector", "NixlPullConnector", "MooncakeStoreConnector"}
        if (
            transfer.kv_connector_module_path
            or not transfer.connector_names()
            or any(
                child.get("kv_connector") not in allowed
                or child.get("kv_connector_module_path")
                for child in transfer._connector_children()
            )
        ):
            return "only NIXL pull and MooncakeStore connectors support gather"
        if (
            transfer.uses_custom_mem_pool()
            or transfer.enable_kv_checksum
            or (
                transfer.kv_cache_access()
                & (KVCacheAccess.LEGACY_IPC | KVCacheAccess.EXPORTS_FD)
            )
        ):
            return "incompatible connector memory pool, IPC, FD export or KV checksum"
    spec = config.speculative_config
    if spec:
        roles = transfer._connector_roles() if transfer else []
        if "kv_producer" not in roles or "kv_consumer" in roles:
            return "speculation requires a disaggregated prefill KV producer"
        if not spec.prefill_context_kv_only:
            draft = spec.draft_model_config
            mtp = {
                "mla": "DeepSeekMTPModel",
                "dsa": "DeepseekV32MTPModel",
                "deepseek_v4": "DeepSeekV4MTPModel",
            }
            if (
                spec.method != "mtp"
                or spec.use_multi_module_mtp()
                or draft is None
                or draft.architecture != mtp[protocol]
                or draft.model_class_overrides
            ):
                return "requires matching single-module MTP"
    if not current_platform.is_cuda():
        return "requires CUDA with NVLink peer access"

    devices = pc.assigned_physical_gpu_ids
    size = pc.decode_context_parallel_size
    if devices and pc.distributed_executor_backend == "mp" and pc.nnodes == 1:
        for start in range(0, pc.world_size, size):
            peers = devices[start : start + size]
            if len(set(peers)) != size or not current_platform.is_fully_connected(
                peers
            ):
                return f"devices {peers} need NVLink peer access"

    try:
        from torch.distributed import _symmetric_memory as symm_mem
    except ImportError:
        return "requires PyTorch symmetric memory"

    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON or not all(
        callable(getattr(symm_mem, attr, None))
        for attr in ("get_mem_pool", "rendezvous")
    ):
        return "requires Triton and PyTorch symmetric memory"
    try:
        _check_attention_backends(config, use_dcp=False)
    except ValueError as error:
        return str(error)
    return None


def _check_attention_backends(config: VllmConfig, *, use_dcp: bool) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.selector import get_attn_backend

    # Probe the selector with the same execution group the layers will see.
    view = copy(config)
    view.parallel_config = pc = copy(config.parallel_config)
    pc.dcp_gather = False
    if not use_dcp:
        pc.decode_context_parallel_size = 1
    spec = config.speculative_config
    if pc.prefill_context_parallel_size > 1:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.pcp_manager import PCPManager

        view.compilation_config = copy(config.compilation_config)
        graphs = view.compilation_config.cudagraph_mode
        if not use_dcp and graphs and graphs.has_full_cudagraphs():
            view.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        try:
            PCPManager.validate_config(
                view, supports_mm_inputs=view.model_config.is_multimodal_model
            )
        except NotImplementedError as error:
            raise ValueError(str(error)) from error
    with set_current_vllm_config(view):
        model = view.model_config
        assert model is not None and not isinstance(model.dtype, str)
        if model.architecture in _V4:
            _check_v4_backend(view)
            return
        heads = model.get_num_attention_heads(pc)
        cache_dtype = view.cache_config.cache_dtype
        sparse = hasattr(model.hf_text_config, "index_topk")
        if sparse:
            # The indexer distributes top-k independently of decoder LSE.
            from vllm.v1.attention.backends.mla.indexer import (
                DeepseekV32IndexerBackend,
                dsa_indexer_uses_fp4,
            )

            dsa_indexer_uses_fp4(view)
            if not DeepseekV32IndexerBackend.supports_head_size(
                getattr(model.hf_text_config, "index_head_dim", 0)
            ):
                raise ValueError("unsupported DSA indexer head size")
        backend = get_attn_backend(
            model.get_head_size(),
            model.dtype,
            cache_dtype,
            use_mla=True,
            use_sparse=sparse,
            num_heads=heads,
        )
        impl = backend.get_impl_cls()
        if (
            spec
            and (use_dcp or pc.prefill_context_parallel_size > 1)
            and (pc.cp_kv_cache_interleave_size > 1 or not use_dcp)
            and not impl.supports_mtp_with_cp_non_trivial_interleave_size
        ):
            raise ValueError(f"{backend.get_name()} lacks MTP with page interleave")
        if use_dcp:
            if not backend.supports_dcp() or not impl.can_return_lse_for_decode:
                raise ValueError(f"{backend.get_name()} lacks DCP decode LSE")
            if backend.get_name() == "FLASHMLA_SPARSE":
                _check_flashmla_dcp(view, heads)
        if spec and not spec.prefill_context_kv_only and spec.method == "mtp":
            draft = spec.draft_model_config
            if draft is not None and draft.use_mla:
                view.model_config = draft
                view.cache_config = copy(config.cache_config)
                view.cache_config.cache_dtype = spec.kv_cache_dtype or cache_dtype
                view.speculative_config = None
                pc.tensor_parallel_size = (
                    spec.draft_tensor_parallel_size or pc.tensor_parallel_size
                )
                if use_dcp:
                    pc.decode_context_parallel_size = (
                        spec.draft_decode_context_parallel_size
                        or pc.decode_context_parallel_size
                    )
                _check_attention_backends(
                    view, use_dcp=pc.decode_context_parallel_size > 1
                )


def _check_flashmla_dcp(config: VllmConfig, heads: int) -> None:
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FP8_SPARSE_DECODE_MAX_HEADS,
        use_fp8_mixed_batch,
    )
    from vllm.v1.kv_cache_interface import is_quantized_kv_cache

    pc = config.parallel_config
    dtype = config.cache_config.cache_dtype
    pcp = pc.prefill_context_parallel_size
    quantized = is_quantized_kv_cache(dtype)
    if pcp > 1 and (not quantized or dtype == "nvfp4_ds_mla"):
        raise ValueError("combined FlashMLA PCP and DCP requires fp8_ds_mla")
    if quantized:
        group = pc.decode_context_parallel_size // pcp
        if heads * group > FP8_SPARSE_DECODE_MAX_HEADS or (
            pcp == 1 and not use_fp8_mixed_batch(heads, False, False)
        ):
            raise ValueError("FlashMLA sparse DCP exceeds the supported head count")


def _check_v4_backend(config: VllmConfig) -> None:
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum as Backend

    model = config.model_config
    assert model is not None and not isinstance(model.dtype, str)
    capability = current_platform.get_device_capability()
    if capability is None:
        raise ValueError("unknown CUDA device capability")
    selected = config.attention_config.backend
    if config.attention_config.backend_per_kind:
        raise ValueError("DeepSeek-V4 ignores backend_per_kind overrides")
    if selected is None and capability.major == 12:
        selected = Backend.FLASHINFER_MLA_SPARSE_DSV4
    if selected in (None, Backend.FLASHMLA_SPARSE):
        selected = Backend.FLASHMLA_SPARSE_DSV4
    if selected.is_overridden() or selected not in (
        Backend.FLASHMLA_SPARSE_DSV4,
        Backend.FLASHINFER_MLA_SPARSE_DSV4,
    ):
        raise ValueError(f"{selected.name} is not a DeepSeek-V4 backend")
    cache = config.cache_config
    reasons = selected.get_class().validate_configuration(
        head_size=model.get_head_size(),
        dtype=model.dtype,
        kv_cache_dtype=cast("CacheDType", cache.cache_dtype),
        block_size=cache.block_size if cache.user_specified_block_size else None,
        use_mla=True,
        has_sink=True,
        use_sparse=True,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=capability,
        attn_type=AttentionType.DECODER,
        use_non_causal=config.attention_config.use_non_causal,
        use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
        use_kv_connector=config.kv_transfer_config is not None,
    )
    if cache.user_specified_block_size and cache.block_size != 256:
        reasons.append("gather requires one 256-token page per block")
    if reasons:
        raise ValueError(f"{selected.name}: {', '.join(reasons)}")


def validate_gather_interleave(config: VllmConfig, groups: list[KVCacheGroup]) -> None:
    pc = config.parallel_config
    sharded = [g for g in groups if g.dcp_sharded]
    if not sharded or any(
        spec.page_size_bytes % 8 for g in sharded for spec in g.kv_cache_specs.values()
    ):
        raise ValueError("DCP gather requires sharded KV pages aligned to 8 bytes")
    sizes = {g.block_size for g in sharded}
    if (
        not pc._allow_auto_resolve_cp_interleave_size
        or pc.cp_kv_cache_interleave_size != 1
    ) and sizes != {pc.cp_kv_cache_interleave_size}:
        raise ValueError("--cp-kv-cache-interleave-size must match each local KV page")
    if pc.dcp_kv_cache_interleave_size != 1 and sizes != {
        pc.dcp_kv_cache_interleave_size
    }:
        raise ValueError("--dcp-kv-cache-interleave-size must match each local KV page")
    if config.kv_transfer_config and config.kv_transfer_config.is_kv_transfer_instance:
        sizes = {g.block_size for g in sharded if g.enable_kv_transfer}
        if len(sizes) > 1:
            raise ValueError("KV transfer requires a uniform DCP gather page size")
    if len(sizes) == 1:
        pc.cp_kv_cache_interleave_size = sizes.pop()
