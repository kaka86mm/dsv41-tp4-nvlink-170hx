# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Standard
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any
import math
# >>> LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:import_os BEGIN
import os
# <<< LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:import_os END
import sys

# Third Party
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

try:
    # Third Party
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
except ImportError:
    # Older vLLM builds do not expose HMA. They cannot route per-group
    # request-finished calls, but keeping the class importable preserves
    # legacy single-group behavior.
    class SupportsHMA:  # type: ignore[no-redef]
        pass

try:
    # Third Party
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )
except ImportError:
    KVConnectorTransferResults = None  # type: ignore[assignment,misc]


# Third Party
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus
import torch
import zmq

# First Party
from lmcache.banner import print_banner_once
from lmcache.integration.vllm.experimental import dispatch
from lmcache.integration.vllm.kv_cache_group_edits import (
    apply_kv_cache_group_edits,
    validate_kv_cache_groups,
)
from lmcache.integration.vllm.kv_cache_groups import (
    create_engine_group_infos_from_vllm,
    get_tokens_per_block,
    is_prefix_cacheable_spec,
)
from lmcache.integration.vllm.lazy_offload_pending_store import (
    LazyOffloadPendingStore,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    LMCacheMPWorkerMetadata,
)
from lmcache.integration.vllm.utils import (
    mla_only,
    vllm_layout_hints,
)
from lmcache.utils import init_logger as lmcache_init_logger

try:
    # First Party
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        LMCacheMPSchedulerAdapter,
        LMCacheMPWorkerAdapter,
        ParallelStrategy,
    )

    try:
        # First Party
        from lmcache.v1.multiprocess.custom_types import (  # type: ignore[attr-defined]
            RequestAllocationRecord,
        )
    except ImportError:
        # First Party
        from lmcache.v1.multiprocess.custom_types import (
            BlockAllocationRecord as RequestAllocationRecord,
        )
except ImportError:
    # Third Party
    from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration import (  # type: ignore[assignment,no-redef]
        LMCacheMPSchedulerAdapter,
        LMCacheMPWorkerAdapter,
        ParallelStrategy,
    )

    # First Party
    from lmcache.v1.multiprocess.custom_types import (
        BlockAllocationRecord as RequestAllocationRecord,
    )

if TYPE_CHECKING:
    # Third Party
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = lmcache_init_logger(__name__)

_DCP_LAYOUT_NAMESPACE = "##lmcache-dcp-layout-v1-"
_MAX_LCM_EXPANSION_FACTOR = 4


# Helper functions
def _has_preemption_reqs(scheduler_output: SchedulerOutput) -> bool:
    """Return whether the scheduler output contains preemption-related requests.

    Checks for the presence of resumed or preempted requests in the
    scheduler output.

    A preemption is detected if:
    - ``scheduled_cached_reqs.resumed_req_ids``: Requests resumed from
      preemption this step.
    - ``scheduler_output.preempted_req_ids``: Requests preempted this step.

    Args:
        scheduler_output: The vLLM scheduler output for this step.

    Returns:
        True if preemption-related requests exist, False otherwise.
    """
    cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)

    # Primary signal: requests resumed from preemption this step.
    resumed_ids = getattr(cached_reqs, "resumed_req_ids", None)
    if resumed_ids:
        logger.warning("<preempted> by resumed requests: %s", resumed_ids)
        return True

    # Primary signal: requests preempted this step.
    preempted_ids = getattr(scheduler_output, "preempted_req_ids", None)
    if preempted_ids:
        logger.warning("<preempted> by preempted requests: %s", preempted_ids)
        return True

    return False


def _iter_kv_cache_specs(kv_cache_config: "KVCacheConfig | None") -> Iterable[Any]:
    """Yield leaf KV cache specs without depending on a vLLM helper API."""
    if kv_cache_config is None:
        return
    for group in kv_cache_config.kv_cache_groups:
        group_spec = group.kv_cache_spec
        per_layer_specs = getattr(group_spec, "kv_cache_specs", None)
        if isinstance(per_layer_specs, dict):
            yield from per_layer_specs.values()
        else:
            yield group_spec


def get_group_tokens_per_block(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig | None",
) -> list[int]:
    """Return each KV cache group's effective block span in tokens.

    Attention pages are local DCP shards and therefore cover
    ``spec.block_size * dcp_size`` global tokens. Recurrent-state pages are
    replicated and retain their physical ``spec.block_size`` span. Groups
    whose spec is not prefix cacheable (vLLM's per-request
    ``CircularBufferSpec`` / ``KpoolTailSpec`` scratch rings) hold no
    positional KV and are reported as ``0``. When vLLM does not provide
    group metadata, preserve the legacy single-group rule.

    Args:
        vllm_config: The active vLLM configuration.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        The effective token span of each KV cache group.
    """
    dcp_size = getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)
    groups = (
        getattr(kv_cache_config, "kv_cache_groups", ()) or ()
        if kv_cache_config is not None
        else ()
    )
    return [
        get_tokens_per_block(group.kv_cache_spec, dcp_size)
        if is_prefix_cacheable_spec(group.kv_cache_spec)
        else 0
        for group in groups
    ] or [vllm_config.cache_config.block_size * dcp_size]


def get_vllm_scheduler_block_size(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig | None",
) -> int:
    """Return vLLM's scheduler block size for the resolved cache groups.

    The scheduler boundary must align with every cache group, so vLLM uses the
    least common multiple of their effective block spans.

    Args:
        vllm_config: The active vLLM configuration.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        The scheduler block size in tokens.
    """
    group_spans = [
        span
        for span in get_group_tokens_per_block(vllm_config, kv_cache_config)
        if span > 0
    ]
    if not group_spans:
        raise ValueError("no prefix-cacheable KV cache group to serve")
    scheduler_block_size = math.lcm(*group_spans)
    largest_group_span = max(group_spans)
    if scheduler_block_size > largest_group_span * _MAX_LCM_EXPANSION_FACTOR:
        logger.warning(
            "LMCache resolved a scheduler block of %d tokens from group spans "
            "%s (%0.1fx the largest span). Near-coprime group geometry can "
            "make cache chunks too coarse to be useful.",
            scheduler_block_size,
            group_spans,
            scheduler_block_size / largest_group_span,
        )
    return scheduler_block_size


def get_dcp_decorated_model_name(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig | None" = None,
) -> str:
    """Decorate the model name with its non-trivial DCP interleave layout.

    Embedding the DCP interleave size in the LMCache model name prevents a
    changed interleave from hitting objects with an incompatible byte layout.

    Args:
        vllm_config: The active vLLM configuration.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        The decorated cache model name, or the original model name when DCP or
        interleaving is inactive.
    """
    model_name = vllm_config.model_config.model
    parallel_config = vllm_config.parallel_config
    dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1)
    interleave = original = getattr(parallel_config, "cp_kv_cache_interleave_size", 1)
    # adjust_dcp_kv_cache_interleave_size runs per worker, so the scheduler's
    # config keeps the pre-adjustment value. Delegate to vLLM (idempotent, and
    # gated differently across versions), then restore what it owns.
    adjust = getattr(vllm_config, "adjust_dcp_kv_cache_interleave_size", None)
    if adjust is not None and kv_cache_config is not None:
        try:
            adjust(kv_cache_config)
            interleave = getattr(
                parallel_config, "cp_kv_cache_interleave_size", original
            )
        finally:
            parallel_config.cp_kv_cache_interleave_size = original
    if dcp_size <= 1 or interleave == 1:
        return model_name
    return f"{model_name}{_DCP_LAYOUT_NAMESPACE}d{dcp_size}-interleave{interleave}"


def get_resolved_attention_block_sizes(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig | None",
) -> set[int]:
    """Return physical block sizes for resolved attention cache groups.

    Args:
        vllm_config: The active vLLM configuration.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        The resolved attention block sizes. Falls back to vLLM's cache block
        size when group metadata is unavailable.
    """
    block_sizes = {
        spec.block_size
        for spec in _iter_kv_cache_specs(kv_cache_config)
        if any(cls.__name__ == "AttentionSpec" for cls in type(spec).__mro__)
    }
    if block_sizes:
        return block_sizes
    return {vllm_config.cache_config.block_size}


def validate_mamba_step_alignment(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig | None" = None,
) -> None:
    """Reject scheduler configs whose steps cannot advance a whole Mamba block.

    In ``mamba_cache_mode="align"`` vLLM snapshots the recurrent state only at
    the end of each scheduler step, on the last block the step advanced. A step
    advancing more than one block fills the skipped block-table positions with
    the null block (``MambaManager.allocate_new_blocks``); LMCache handles those
    safely -- ``store`` never commits an all-null-block chunk and ``retrieve``
    loads only each object group's sliding-window suffix -- so
    ``max_num_batched_tokens`` may exceed ``2 * block_size`` (with
    ``--separate-object-groups``). Only the lower bound remains: a step must
    advance at least one full block, or vLLM's block-aligned splitting
    (``Scheduler._mamba_block_aligned_split``) yields empty chunks and prefill
    cannot progress.

    Args:
        vllm_config: The vLLM config; only Mamba-hybrid models in ``align``
            cache mode are constrained, others pass.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        None.

    Raises:
        ValueError: If Mamba groups have inconsistent block sizes or
            ``max_num_batched_tokens < block_size``.
    """
    if getattr(vllm_config.cache_config, "mamba_cache_mode", "none") != "align":
        return
    mamba_block_sizes = {
        spec.block_size
        for spec in _iter_kv_cache_specs(kv_cache_config)
        if any(cls.__name__ == "MambaSpec" for cls in type(spec).__mro__)
    }
    if len(mamba_block_sizes) > 1:
        raise ValueError(
            "All Mamba KV cache groups must use one physical block size; got "
            f"{sorted(mamba_block_sizes)}."
        )
    block_size = (
        next(iter(mamba_block_sizes))
        if mamba_block_sizes
        else vllm_config.cache_config.block_size
    )
    max_batched = vllm_config.scheduler_config.max_num_batched_tokens
    if max_batched < block_size:
        raise ValueError(
            f"Mamba-hybrid models with LMCache require "
            f"max_num_batched_tokens >= block_size so every prefill step "
            f"advances at least one full block; got "
            f"max_num_batched_tokens={max_batched}, block_size={block_size}. "
            f"Set --max-num-batched-tokens to at least {block_size}."
        )


def validate_dcp_support(
    vllm_config: VllmConfig,
    n_servers: int,
    kv_cache_config: "KVCacheConfig | None" = None,
) -> None:
    """Reject decode-context-parallel topologies this connector cannot serve.

    These would silently store wrong or incomplete KV, so fail at startup
    instead. ``dcp > tp`` is not re-checked; vLLM's ``ParallelConfig``
    already rejects it.

    Args:
        vllm_config: The active vLLM configuration.
        n_servers: The number of LMCache servers backing the deployment.
        kv_cache_config: vLLM's resolved KV cache group configuration.

    Returns:
        None.

    Raises:
        ValueError: On an unsupported DCP topology (``dcp_size == 1``
            always passes).
    """
    pc = vllm_config.parallel_config
    dcp_size = getattr(pc, "decode_context_parallel_size", 1)
    if dcp_size <= 1:
        return

    pcp_size = getattr(pc, "prefill_context_parallel_size", 1)
    if pcp_size > 1:
        raise ValueError(
            "LMCacheMPConnector does not support prefill-context parallelism "
            f"together with DCP (got pcp={pcp_size}, dcp={dcp_size})."
        )

    interleave = getattr(pc, "cp_kv_cache_interleave_size", 1)
    attention_block_sizes = get_resolved_attention_block_sizes(
        vllm_config, kv_cache_config
    )
    incompatible_block_sizes = sorted(
        block_size
        for block_size in attention_block_sizes
        if interleave > block_size or block_size % interleave != 0
    )
    if incompatible_block_sizes:
        raise ValueError(
            f"cp_kv_cache_interleave_size ({interleave}) must be no greater "
            "than and evenly divide every resolved attention block size; "
            f"incompatible sizes: {incompatible_block_sizes}."
        )

    ranks_per_server = pc.world_size // n_servers
    if ranks_per_server < dcp_size:
        raise ValueError(
            f"Each LMCache server needs at least decode_context_parallel_size "
            f"({dcp_size}) ranks to hold a complete set of shards, but "
            f"{n_servers} server(s) leave only {ranks_per_server} rank(s) "
            "each. Use fewer servers or a smaller DCP size."
        )


def build_parallel_strategy_from_vllm_config(
    vllm_config: "VllmConfig",
    n_servers: int,
) -> ParallelStrategy:
    """Build a ParallelStrategy from a vLLM config.

    Centralises the (vllm_config -> KV parallel geometry) mapping.

    Args:
        vllm_config: The vLLM configuration object.
        n_servers: Number of LMCache servers backing this deployment.

    Returns:
        The constructed ParallelStrategy.
    """
    pc = vllm_config.parallel_config
    return ParallelStrategy(
        mla_only=mla_only(vllm_config.model_config),
        vllm_world_size=pc.world_size,
        vllm_worker_id=pc.rank,
        tp_size=pc.tensor_parallel_size,
        pp_size=pc.pipeline_parallel_size,
        n_servers=n_servers,
        dcp_size=getattr(pc, "decode_context_parallel_size", 1),
    )


def _ensure_transport_scheme(server_url: str) -> str:
    """Ensure a multiprocess server URL carries a transport scheme.

    Preserve explicit schemes so the request client factory can select the
    transport. Bare endpoints retain the legacy ZMQ TCP behavior.

    Args:
        server_url: A server URL, with or without a ``<scheme>://`` prefix.

    Returns:
        The URL with a transport scheme, defaulting to ``tcp://``.
    """
    if "://" in server_url:
        return server_url
    return f"tcp://{server_url}"


class LMCacheMPConnector(KVConnectorBase_V1, SupportsHMA):
    """
    The connector for LMCache multi-process mode.

    Extra configs (kv_transfer_config.extra_config):

    Multi-server deployment:
    - lmcache.mp.server_urls: server URL list or comma-separated string,
      e.g. "tcp://host1:6667,tcp://host2:6667".

    Single-server deployment:
    - lmcache.mp.host: the host of the LMCache server.
    - lmcache.mp.port: the port of the LMCache server.

    - lmcache.mp.mq_timeout: timeout (seconds) for message queue requests.
    - lmcache.mp.heartbeat_interval: interval (seconds) between server
      heartbeat pings.
    - lmcache.mp.eager_prefetch: submit the LMCache lookup when a request
      enters vLLM's waiting queue. Disabled by default.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ):
        # Older supported vLLM releases allow connectors to omit this value,
        # while current vLLM's type declaration requires it.
        super().__init__(vllm_config, role, kv_cache_config)  # type: ignore[arg-type]

        # Fail fast, before the server handshake below.
        kv_cache_config = getattr(self, "_kv_cache_config", None)
        validate_mamba_step_alignment(vllm_config, kv_cache_config)
        validate_kv_cache_groups(kv_cache_config)

        group_tokens_per_block = get_group_tokens_per_block(
            vllm_config, kv_cache_config
        )
        scheduler_block_size = get_vllm_scheduler_block_size(
            vllm_config, kv_cache_config
        )
        cache_model_name = get_dcp_decorated_model_name(vllm_config, kv_cache_config)

        assert vllm_config.kv_transfer_config is not None

        self._eager_prefetch: bool = bool(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "lmcache.mp.eager_prefetch", False
            )
        )
        self._mamba_relocation_window = 0

        # Multi-server: prefer lmcache.mp.server_urls (list or comma-separated
        # string) over the single-server lmcache.mp.host / lmcache.mp.port.
        server_urls_cfg = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache.mp.server_urls", None
        )
        if server_urls_cfg:
            if isinstance(server_urls_cfg, list):
                server_urls = [u.strip() for u in server_urls_cfg if u.strip()]
            else:
                server_urls = [
                    u.strip() for u in server_urls_cfg.split(",") if u.strip()
                ]
        else:
            # Legacy single-server fallback.
            server_host = vllm_config.kv_transfer_config.get_from_extra_config(
                "lmcache.mp.host", "tcp://localhost"
            )
            server_port = vllm_config.kv_transfer_config.get_from_extra_config(
                "lmcache.mp.port", 5555
            )
            server_urls = [f"{server_host}:{server_port}"]

        # Preserve explicit transport schemes and default bare host:port
        # endpoints to the legacy ZMQ TCP transport.
        server_urls = [_ensure_transport_scheme(u) for u in server_urls]

        # The server count is derived from lmcache.mp.server_urls.
        n_servers = len(server_urls)

        validate_dcp_support(vllm_config, n_servers, kv_cache_config)

        logger.info(
            "Resolved LMCache MP geometry: group_tokens_per_block=%s, "
            "scheduler_block_size=%d, cache_model_name=%s",
            group_tokens_per_block,
            scheduler_block_size,
            cache_model_name,
        )

        assert vllm_config.parallel_config.world_size % n_servers == 0, (
            f"world_size ({vllm_config.parallel_config.world_size}) must be "
            f"divisible by n_servers ({n_servers})"
        )

        # Multi-server + DP is not supported yet.
        dp_size = getattr(vllm_config.parallel_config, "data_parallel_size", 1)
        if n_servers > 1 and dp_size > 1:
            raise ValueError(
                "LMCacheMPConnector multi-server mode (n_servers > 1) does not "
                f"support data parallelism yet; got dp_size={dp_size}. "
                "DP across multiple LMCache servers will be "
                "supported in a follow-up PR."
            )

        # Multi-server + MLA: only TP is supported (no PP).
        # PP splits layers across nodes, which would cause per-piece
        # reader counts to vary per (server, pp_stage) pair and break
        # the single-``tp_size`` LOOKUP / FREE_LOOKUP_LOCKS protocol.
        # Non-MLA mode is not affected by this restriction.
        if n_servers > 1:
            pp_size = vllm_config.parallel_config.pipeline_parallel_size
            if pp_size > 1:
                raise ValueError(
                    "LMCacheMPConnector multi-server mode only supports "
                    "tensor parallelism (TP), not pipeline parallelism (PP). "
                    f"Got pp_size={pp_size}."
                )

        zmq_context = zmq.Context.instance()
        parallel_strategy = build_parallel_strategy_from_vllm_config(
            vllm_config, n_servers
        )

        self.dispatcher = None

        dcp_size = parallel_strategy.dcp_size
        self._dcp_size = dcp_size

        # Lazy offload configuration: when enabled, store operations are
        # deferred until some threshold is reached, rather than submitted at every step
        self.lazy_offload = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache.mp.lazy_offload", False
        )

        if self.role == KVConnectorRole.SCHEDULER:
            # Banner from the scheduler role only, so tensor-parallel
            # deployments print it once rather than once per worker.
            print_banner_once(sys.stderr)
            self.scheduler_adapter = LMCacheMPSchedulerAdapter(
                server_urls=server_urls,
                context=zmq_context,
                model_name=cache_model_name,
                vllm_block_size=scheduler_block_size,
                parallel_strategy=parallel_strategy,
                extra_config=vllm_config.kv_transfer_config.kv_connector_extra_config,
            )
            self.request_trackers: dict[str, LMCacheMPRequestTracker] = {}
            spec_config = getattr(vllm_config, "speculative_config", None)
            if (
                getattr(vllm_config.cache_config, "mamba_cache_mode", "none")
                == "align"
                and spec_config is not None
            ):
                self._mamba_relocation_window = int(
                    getattr(spec_config, "num_speculative_tokens", 0) or 0
                )

            # GPU block pool reference
            self._gpu_block_pool: "BlockPool | None" = None

            # Initialize pending store for lazy offload mode
            if self.lazy_offload:
                self._pending_store = LazyOffloadPendingStore(
                    vllm_config.kv_transfer_config.kv_connector_extra_config
                )
        elif self.role == KVConnectorRole.WORKER:
            # Node routing: a worker connects only to its local LMCache server.
            # Global ranks are assigned to nodes in contiguous blocks:
            #   node 0 → ranks [0, ranks_per_node),
            #   node 1 → [ranks_per_node, 2 * ranks_per_node), ...
            ranks_per_node = parallel_strategy.vllm_world_size // n_servers
            local_server_url = server_urls[
                parallel_strategy.vllm_worker_id // ranks_per_node
            ]
            self.worker_adapter = LMCacheMPWorkerAdapter(
                server_url=local_server_url,
                context=zmq_context,
                model_name=cache_model_name,
                vllm_block_size=scheduler_block_size,
                parallel_strategy=parallel_strategy,
                extra_config=vllm_config.kv_transfer_config.kv_connector_extra_config,
            )
            if self.transfer_intermediate_tensors:
                # First Party
                from lmcache.integration.vllm.experimental import (
                    FeatureContext,
                    init_dispatcher,
                )
                from lmcache.v1.multiprocess.modules.experimental import TRANSFER_QUERY

                ctx = FeatureContext(
                    worker_adapter=self.worker_adapter,
                )
                requested = (
                    {TRANSFER_QUERY} if self.transfer_intermediate_tensors else set()
                )
                self.dispatcher = init_dispatcher(ctx, requested)
                self.worker_adapter.dispatcher = self.dispatcher
        else:
            raise ValueError(f"Unknown KVConnectorRole: {self.role}")

        # Tokens covered by one paged chunk (one block ID) of each engine
        # group, from the group's KV cache spec. Hybrid models can mix
        # different values (e.g. gemma-4: sliding-window groups 32,
        # full-attention groups 16; DeepSeek V4: 256/64/8/4). Falls back to
        # the engine's base block size when no group metadata is available
        # (single non-hybrid group).
        # A ``0`` marks a non-positional group (spec not prefix cacheable,
        # e.g. vLLM's per-request ``CircularBufferSpec`` ring buffer): it is
        # excluded from registration, block-id slicing and capacity math.
        self._group_tokens_per_block = group_tokens_per_block
        positional_tokens_per_block = [
            t for t in self._group_tokens_per_block if t != 0
        ]
        for engine_group_idx, tokens_per_block in enumerate(
            self._group_tokens_per_block
        ):
            if tokens_per_block < 0:
                raise ValueError(
                    f"group {engine_group_idx} tokens_per_block "
                    f"{tokens_per_block} must be positive"
                )
        if not positional_tokens_per_block:
            raise ValueError("no prefix-cacheable KV cache group to serve")
        # Engine group used for flat (single-group) telemetry.
        self._primary_group_idx = self._group_tokens_per_block.index(
            positional_tokens_per_block[0]
        )
        # Smallest token count aligned to every group's paged-chunk
        # boundary; used to round down vLLM APC hit counts.
        self._hit_alignment_tokens = math.lcm(*positional_tokens_per_block)
        # Recurrent (Mamba/GDN) and sliding-window groups only keep reusable
        # state snapshots at retained prefix-cache checkpoints. vLLM's sparse
        # retention (prefix_cache_retention_interval=0) keeps only the latest
        # replay boundary, so stored chunks would carry null state pages and
        # a hit ending on one resumes from a wrong state. Require checkpoints
        # on every LMCache chunk boundary.
        needs_checkpoints = any(
            is_prefix_cacheable_spec(spec)
            and any(
                c.__name__ == "MambaSpec" or "SlidingWindow" in c.__name__
                for c in type(spec).__mro__
            )
            for spec in _iter_kv_cache_specs(kv_cache_config)
        )
        if needs_checkpoints and self.role == KVConnectorRole.SCHEDULER:
            interval = getattr(
                vllm_config.cache_config, "prefix_cache_retention_interval", None
            )
            chunk = self.scheduler_adapter.lmcache_tokens_per_chunk
            if interval is not None and (interval == 0 or chunk % interval != 0):
                raise ValueError(
                    "This model has recurrent or sliding-window KV cache groups; "
                    "LMCache needs a state checkpoint at every chunk boundary. "
                    f"Set --prefix-cache-retention-interval to a divisor of the "
                    f"LMCache chunk size ({chunk}, e.g. {chunk}), got {interval}."
                )
        if self.role == KVConnectorRole.SCHEDULER:
            # Chunk boundaries must land on every group's paged-chunk
            # boundary so per-group block-id slicing stays aligned.
            lmcache_tokens_per_chunk = self.scheduler_adapter.lmcache_tokens_per_chunk
            for engine_group_idx, tokens_per_block in enumerate(
                self._group_tokens_per_block
            ):
                if tokens_per_block and lmcache_tokens_per_chunk % tokens_per_block:
                    raise ValueError(
                        f"LMCache chunk size {lmcache_tokens_per_chunk} must be "
                        f"a multiple of group {engine_group_idx} "
                        f"tokens_per_block {tokens_per_block}"
                    )

    @property
    def role(self) -> KVConnectorRole:
        return self._role

    @property
    def transfer_intermediate_tensors(self) -> bool:
        cfg = self._vllm_config.kv_transfer_config
        if cfg is None:
            return False
        vllm_transfer = cfg.get_from_extra_config(
            "lmcache.mp.transfer_intermediate_tensors", False
        )
        return vllm_transfer

    # ==============================
    # Worker-side methods
    # ==============================

    def _get_connector_metadata(self) -> KVConnectorMetadata:
        """Get the connector metadata.

        This function should only be called inside the connector.

        Returns:
            ConnectorMetadata: the connector metadata.
        """

        # Should only be called while set to valid metadata.
        assert self._connector_metadata is not None
        return self._connector_metadata

    @staticmethod
    def _inject_dsv41_host_kv_caches(
        kv_cache_config: Any,
        kv_caches: dict[str, torch.Tensor],
    ) -> tuple[Any, dict[str, torch.Tensor]]:
        """When DeepSeek-V4.1 Host KV Offload is active, register its shared
        `/dev/shm` compressed KV pool with LMCache's POSIX-SHM wrapper and
        inject the 4 offloaded compressed KV layers right before their matching
        `.indexer.k_cache` layers so L2 NVMe store/retrieve and 2P->4D PD
        transfers use direct zero-PCIe host memcpy with byte-identical layouts.
        """
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload import (
                get_host_kv_offload_manager,
                host_kv_offload_enabled,
            )
        except Exception:
            return kv_cache_config, kv_caches

        if not host_kv_offload_enabled():
            return kv_cache_config, kv_caches
        mgr = get_host_kv_offload_manager()
        if mgr is None or not mgr.layers:
            return kv_cache_config, kv_caches

        import copy as _copy
        import dataclasses as _dc
        import os as _os

        from lmcache.v1.platform.cpu.shm import register_external_shm_storage

        pool = mgr.host_pool
        if pool.raw_tensor is not None and pool.shm_path:
            shm_name = "/" + _os.path.basename(pool.shm_path)
            register_external_shm_storage(
                pool.raw_tensor, shm_name, segment_nbytes=pool.total_bytes
            )

        # Map each offloaded source layer_id -> its indexer.k_cache layer name.
        idx_by_lid: dict[int, str] = {}
        for name in kv_caches:
            if not name.endswith(".indexer.k_cache"):
                continue
            for lid in mgr.layers:
                if f".layers.{lid}." in name or name.startswith(f"layers.{lid}."):
                    idx_by_lid[lid] = name
                    break
        if not idx_by_lid:
            return kv_cache_config, kv_caches

        # Rebuild kv_caches inserting each compressed KV layer immediately
        # before its matching indexer.k_cache (exact same order as pure-GPU 2P).
        idx_to_lid = {v: k for k, v in idx_by_lid.items()}
        new_kv_caches: dict[str, torch.Tensor] = {}
        injected: dict[str, tuple[str, int]] = {}  # idx_name -> (cmp_name, head_size)
        for name, tensor in kv_caches.items():
            if name in idx_to_lid:
                lid = idx_to_lid[name]
                cmp_name = name[: -len(".indexer.k_cache")]
                if cmp_name not in kv_caches:
                    st = mgr.layers[lid]
                    states_per_blk = st.spec.states_per_block
                    num_blks = int(tensor.shape[0])
                    hs = int(st.host_cache.shape[-1])
                    cmp_flat = st.host_cache[: num_blks * states_per_blk]
                    cmp_view = (
                        cmp_flat.view(num_blks, states_per_blk, hs)
                        if tensor.ndim == 3
                        else cmp_flat.view(num_blks, 1, states_per_blk, hs)
                    )
                    new_kv_caches[cmp_name] = cmp_view
                    injected[name] = (cmp_name, hs)
            new_kv_caches[name] = tensor

        if not injected or kv_cache_config is None:
            return kv_cache_config, new_kv_caches

        new_cfg = _copy.copy(kv_cache_config)
        new_groups = []
        for group in kv_cache_config.kv_cache_groups:
            if not any(n in injected for n in group.layer_names):
                new_groups.append(group)
                continue
            leaf_specs = getattr(group, "kv_cache_specs", None)
            if leaf_specs is None:
                leaf_specs = getattr(group.kv_cache_spec, "kv_cache_specs", None)
            new_leaf_specs: dict[str, Any] = {}
            new_names: list[str] = []
            for n in group.layer_names:
                if n in injected:
                    cmp_name, cmp_hs = injected[n]
                    new_names.append(cmp_name)
                    if isinstance(leaf_specs, dict) and n in leaf_specs:
                        orig_spec = leaf_specs[n]
                        if hasattr(orig_spec, "head_size"):
                            if _dc.is_dataclass(orig_spec):
                                c_spec = _dc.replace(orig_spec, head_size=cmp_hs)
                            else:
                                c_spec = _copy.copy(orig_spec)
                                c_spec.head_size = cmp_hs
                        else:
                            c_spec = _copy.copy(orig_spec)
                        new_leaf_specs[cmp_name] = c_spec
                new_names.append(n)
                if isinstance(leaf_specs, dict) and n in leaf_specs:
                    new_leaf_specs[n] = leaf_specs[n]
            if hasattr(group, "kv_cache_specs"):
                if _dc.is_dataclass(group):
                    g_copy = _dc.replace(group, kv_cache_specs=new_leaf_specs)
                else:
                    g_copy = _copy.copy(group)
                    g_copy.kv_cache_specs = new_leaf_specs
            else:
                g_copy = _copy.copy(group)
                g_copy.layer_names = new_names
                if new_leaf_specs:
                    spec_copy = _copy.copy(group.kv_cache_spec)
                    if _dc.is_dataclass(spec_copy):
                        spec_copy = _dc.replace(spec_copy, kv_cache_specs=new_leaf_specs)
                    else:
                        spec_copy.kv_cache_specs = new_leaf_specs
                    g_copy.kv_cache_spec = spec_copy
            new_groups.append(g_copy)
        new_cfg.kv_cache_groups = new_groups
        logger.info(
            "Injected %d DeepSeek-V4.1 Host-SHM compressed KV layers into LMCache "
            "(zero-PCIe direct transfer)",
            len(injected),
        )
        return new_cfg, new_kv_caches

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args:
            kv_caches: dictionary of layer names, kv cache
        """
        logger.info("Registering kv caches!")
        kv_cache_config = getattr(self, "_kv_cache_config", None)
        kv_cache_config, kv_caches = self._inject_dsv41_host_kv_caches(
            kv_cache_config, kv_caches
        )
        # Must precede both group-info creation and transfer registration so
        # they see the same edited views.
        layout_hints = vllm_layout_hints(self._vllm_config)
        kv_caches = apply_kv_cache_group_edits(
            kv_cache_config, kv_caches, layout_hints=layout_hints
        )
        engine_group_infos = create_engine_group_infos_from_vllm(
            kv_cache_config,
            kv_caches,
            layout_hints=layout_hints,
            dcp_size=self._dcp_size,
        )
        self.worker_adapter.register_kv_caches(
            kv_caches,
            engine_group_infos=engine_group_infos,
            layout_hints=layout_hints,
        )
        if self.dispatcher is not None:
            dispatch(
                self.dispatcher,
                "register",
                kv_caches=kv_caches,
                kv_cache_config=kv_cache_config,
                vllm_config=self._vllm_config,
            )
        return

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """
        Start loading the KV cache from the connector to vLLM's paged
        KV buffer. This is called from the forward context before the
        forward pass to enable async loading during model execution.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, LMCacheMPConnectorMetadata)

        request_ids = []
        ops = []
        cache_salts = []
        request_configs_list = []

        for meta in metadata.requests:
            if meta.direction != "RETRIEVE":
                continue
            request_ids.append(meta.request_id)
            ops.append(meta.op)
            cache_salts.append(meta.cache_salt)
            request_configs_list.append(meta.request_configs)

        if len(request_ids) == 0:
            return

        event = self.worker_adapter.create_recorded_event()

        self.worker_adapter.batched_submit_retrieve_requests(
            request_ids,
            ops,
            event,
            cache_salts=cache_salts,
            request_configs_list=request_configs_list,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """
        Start saving a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        if self.dispatcher is not None:
            dispatch(
                self.dispatcher,
                "save_kv_layer",
                layer_name=layer_name,
                metadata=self._get_connector_metadata(),
                attn_metadata=attn_metadata,
                **kwargs,
            )
        return

    def wait_for_save(self):
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, LMCacheMPConnectorMetadata)

        request_ids = []
        ops = []
        cache_salts = []
        request_configs_list = []
        for meta in metadata.requests:
            if meta.direction != "STORE":
                continue
            request_ids.append(meta.request_id)
            ops.append(meta.op)
            cache_salts.append(meta.cache_salt)
            request_configs_list.append(meta.request_configs)

        if len(request_ids) == 0:
            if self.dispatcher is not None:
                dispatch(self.dispatcher, "wait_for_save", event=None)
            return

        event = self.worker_adapter.create_recorded_event()

        self.worker_adapter.batched_submit_store_requests(
            request_ids,
            ops,
            event,
            cache_salts=cache_salts,
            request_configs_list=request_configs_list,
        )
        if self.dispatcher is not None:
            dispatch(self.dispatcher, "wait_for_save", event=event)

    # TODO: How does lmcache driven path handle preemption?
    # NOTE1: handle_preemptions is called by vllm each step regardless
    #        preemption really happens or not.
    # NOTE2: preemption hint is managed by KVConnectorRole.SCHEDULER,
    #        that's why here we have to judge preemption by
    #        need_flush_before_forward flag which is set by SCHEDULER.
    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        """Flush async engine-driven stores only when scheduler metadata requests it.

        Args:
            kv_connector_metadata: Connector metadata produced by the scheduler;
                only acts when it is a :class:`LMCacheMPConnectorMetadata` with
                ``need_flush_before_forward=True``.
        """
        worker_adapter = getattr(self, "worker_adapter", None)
        if self.role != KVConnectorRole.WORKER or worker_adapter is None:
            return
        need_flush_before_forward = (
            isinstance(kv_connector_metadata, LMCacheMPConnectorMetadata)
            and kv_connector_metadata.need_flush_before_forward
        )
        worker_adapter.handle_preemptions(need_flush_before_forward)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens on the worker.
        The scheduler process (via the Executors) will use this output
        to track which workers are done.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """
        if self.lazy_offload:
            val = self.worker_adapter.get_finished_with_lazy_offload()
        else:
            val = self.worker_adapter.get_finished(finished_req_ids)
        # logger.error("Finished req ids: %s, %s", val[0], val[1])
        return val

    def get_transfer_results(self, finished_req_ids: set[str]):
        finished_sending, finished_recving = self.get_finished(finished_req_ids)
        failed_recving = self.worker_adapter.get_failed_retrieve_req_ids()
        finished_recving_set = set(finished_recving or ())
        if failed_recving:
            finished_recving_set.update(failed_recving)
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=finished_recving_set,
            failed_recving=failed_recving,
        )

    def build_connector_worker_meta(self):
        if not self.lazy_offload:
            return None
        completed_store_requests = self.worker_adapter.get_completed_store_requests()
        if completed_store_requests:
            return LMCacheMPWorkerMetadata(
                completed_store_requests=completed_store_requests
            )
        else:
            return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.

        Notes:
            - Applies to both sync- and async-loading requests.
            - Async loading: failed blocks may be reported in any forward pass
              up to and including the pass where the request ID is returned by
              `get_finished()`. Even if failures occur, the request must still
              be reported via `get_finished()`, and the failed block IDs must
              appear here no later than that same pass.
            - Sync loading: failed blocks should be reported in the forward
              pass in which they are detected.
        """
        errors = self.worker_adapter.get_block_ids_with_load_errors()
        if KVConnectorTransferResults is not None:
            # vLLM >= 87d2ad0e raises RuntimeError when block-level
            # invalid_block_ids are reported on multi-KV-cache-group models
            # (e.g., DeepSeek-V4.1) and expects request-level failures via
            # KVConnectorTransferResults.failed_recving instead.
            return set()
        return errors

    def shutdown(self):
        """
        Shutdown the connector. This is called when the worker process
        is shutting down to ensure that all the async operations are
        completed and the connector is cleaned up properly.
        """
        if hasattr(self, "worker_adapter"):
            self.worker_adapter.shutdown()
        if hasattr(self, "scheduler_adapter"):
            self.scheduler_adapter.shutdown()
        return None

    def get_kv_connector_stats(self) -> "KVConnectorStats | None":
        """
        Get the KV connector stats collected during the last interval.
        """
        return None

    # ==============================
    # Scheduler-side methods
    # ==============================

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        """Bind GPU block pool so that we can touch blocks during stores.
        Called by Scheduler after kv_cache_manager is ready."""
        if self.role == KVConnectorRole.SCHEDULER:
            logger.info("Bind GPU block pool in LMCacheMPConnector scheduler")
            self._gpu_block_pool = gpu_block_pool
            if self.lazy_offload:
                self._pending_store.bind_gpu_block_pool(gpu_block_pool)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - An optional number of tokens that can be loaded from the
                  external KV cache beyond what is already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if external KV cache tokens will be loaded
                  asynchronously (between scheduler steps). Must be
                  'False' if the first element is 0.

        Notes:
            The connector should only consider the largest prefix of prompt-
            tokens for which KV cache is actually available at the time of the
            call. If the cache cannot be loaded for some tokens (e.g., due to
            connectivity issues or eviction), those tokens must not be taken
            into account.
        """
        tracker = self._get_or_create_request_tracker(request)
        # TODO: support loading KV for preempted requests in the future
        if request.status == RequestStatus.PREEMPTED:
            return 0, False

        # A failed asynchronous load is bypassed until vLLM admits the request
        # for local computation via update_state_after_alloc().  The scheduler
        # may poll this method repeatedly before that admission; do not submit
        # another lookup or re-enter WAITING_FOR_REMOTE_KVS in the meantime.
        if tracker.state == LMCacheMPRequestState.BYPASS_LMCACHE:
            return 0, False

        # A completed async load normally leaves num_computed_tokens > 0, so
        # the scheduler does not call this method again.  If vLLM reset the
        # request to zero after the worker reported invalid blocks, however,
        # the existing tracker is still READY and describes the failed load.
        # Reusing it would report another external hit without transitioning
        # back through WAITING_FOR_LOAD, leaving the request stuck forever in
        # WAITING_FOR_REMOTE_KVS.  Fail closed for this request instead: drop
        # the stale local lookup/tracker state and let vLLM recompute locally.
        # The server has already released each failed worker's reader share.
        if (
            tracker.state == LMCacheMPRequestState.READY
            and request.num_computed_tokens == 0
            and tracker.num_lmcache_hit_tokens > 0
        ):
            logger.warning(
                "Bypassing LMCache for request %s after a failed async KV load; "
                "the prompt will be recomputed locally.",
                request.request_id,
            )
            self.scheduler_adapter.cleanup_lookup_result(request.request_id)
            tracker.allocated_block_ids.clear()
            tracker.num_stored_tokens = 0
            tracker.num_vllm_hit_tokens = 0
            tracker.num_lmcache_hit_tokens = 0
            tracker.state = LMCacheMPRequestState.BYPASS_LMCACHE
            return 0, False

        # >>> LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:local_covered_guard BEGIN
        # Track #1a: local GPU+HostKV prefix cache already covers every chunk.
        # Skip the redundant LMCache LOOKUP/PREFETCH/LOCK round trip (and avoid
        # re-storing an already-computed local prefix).
        if (
            os.environ.get("VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP", "1") == "1"
            and not self._eager_prefetch
            and num_computed_tokens > 0
        ):
            chunk_sz = int(
                getattr(self.scheduler_adapter, "lmcache_tokens_per_chunk", 0) or 0
            )
            prompt_len = len(request.all_token_ids)
            if chunk_sz > 0 and prompt_len > 0:
                _max_gap = 0
                _max_gap_raw = os.environ.get(
                    "VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS", "0"
                ).strip()
                if _max_gap_raw:
                    try:
                        _max_gap = int(_max_gap_raw)
                    except ValueError:
                        _max_gap = 0
                if _max_gap < 0:
                    _max_gap = 0
                elif _max_gap >= chunk_sz:
                    _max_gap = chunk_sz - 1
                max_possible_ret = ((prompt_len - 1) // chunk_sz) * chunk_sz
                _gap = max_possible_ret - num_computed_tokens
                _local_tail_ok = (
                    _max_gap > 0
                    and _gap <= _max_gap
                    and num_computed_tokens >= chunk_sz
                )
                if _gap <= 0 or _local_tail_ok:
                    _stored_tok = (
                        max_possible_ret
                        if _gap <= 0
                        else (num_computed_tokens // chunk_sz) * chunk_sz
                    )
                    tracker.increase_num_stored_tokens(_stored_tok)
                    tracker.num_vllm_hit_tokens = (
                        num_computed_tokens
                        // self._hit_alignment_tokens
                        * self._hit_alignment_tokens
                    )
                    tracker.num_lmcache_hit_tokens = 0
                    tracker.state = LMCacheMPRequestState.READY
                    _sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
                    if _sc_reqs is None:
                        _sc_reqs = set()
                        self._local_short_circuit_reqs = _sc_reqs
                    _sc_reqs.add(request.request_id)
                    return 0, False
        _sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
        if _sc_reqs is not None:
            _sc_reqs.discard(request.request_id)
        # <<< LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:local_covered_guard END
        self.scheduler_adapter.maybe_submit_lookup_request(
            request.request_id,
            token_ids=tracker.get_token_ids(),
            cache_salt=tracker.cache_salt,
            request_configs=tracker.request_configs,
        )

        ret = self.scheduler_adapter.check_lookup_result(request.request_id)
        if ret is None:
            return None, True

        if ret == 0:
            return 0, False

        assert ret % self.scheduler_adapter.lmcache_tokens_per_chunk == 0

        # When the full prompt hits LMCache (len % chunk_size == 0), vLLM
        # must recompute at least the last token; with SWA bounded replay
        # (DeepSeek-V4.1), the scheduler floors ext_tokens to block_size,
        # allocating fewer blocks than `ret` chunks require and triggering
        # RETRIEVE block ID underflow. Drop the final chunk cleanly and
        # release its lookup lock so the hit stays strictly below prompt
        # length and chunk-aligned.
        if ret == len(request.all_token_ids):
            chunk_sz = self.scheduler_adapter.lmcache_tokens_per_chunk
            trimmed_ret = max(0, ret - chunk_sz)
            self.scheduler_adapter.free_lookup_locks(
                token_ids=tracker.get_token_ids(),
                start=trimmed_ret,
                end=ret,
                request_id=request.request_id,
                cache_salt=tracker.cache_salt,
                request_configs=tracker.request_configs,
            )
            ret = trimmed_ret
            if ret == 0:
                self.scheduler_adapter.cleanup_lookup_result(request.request_id)
                tracker.num_lmcache_hit_tokens = 0
                tracker.state = LMCacheMPRequestState.READY
                return 0, False

        # Update num stored tokens for the tracker
        tracker.increase_num_stored_tokens(ret)

        # Save the vllm and lmcache hit tokens. The vLLM hit count is
        # rounded down to a boundary aligned for every engine group (e.g.
        # a full-prompt APC hit reports ``num_prompt_tokens - 1``), so the
        # retrieve-skip range stays paged-chunk-aligned in all groups.
        tracker.num_vllm_hit_tokens = (
            num_computed_tokens
            // self._hit_alignment_tokens
            * self._hit_alignment_tokens
        )
        tracker.num_lmcache_hit_tokens = ret

        need_to_load = max(0, ret - num_computed_tokens)

        # In full-prompt-hit case, we need to recompute the last token.
        # Without this, num_computed_tokens would equal request.num_tokens,
        # causing num_new_tokens to be 0 and triggering the
        # `assert num_new_tokens > 0` in the scheduler.
        if ret == len(request.all_token_ids):
            need_to_load = max(0, need_to_load - 1)

        logger.debug(
            "vLLM hit is: %d, Need to load is %d", num_computed_tokens, need_to_load
        )
        return need_to_load, need_to_load > 0

    def on_new_request(self, request: "Request") -> None:
        """Submit an LMCache lookup when a request enters the waiting queue.

        Args:
            request (Request): The request object.
        """
        if self.role != KVConnectorRole.SCHEDULER:
            return
        if not self._eager_prefetch or request.resumable:
            return

        tracker = self._get_or_create_request_tracker(request)
        self.scheduler_adapter.maybe_submit_lookup_request(
            request.request_id,
            token_ids=tracker.get_token_ids(),
            cache_salt=tracker.cache_salt,
            request_configs=tracker.request_configs,
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.

        If get_num_new_matched_tokens previously returned True for a
        request, this function may be called twice for that same request -
        first when blocks are allocated for the connector tokens to be
        asynchronously loaded into, and second when any additional blocks
        are allocated, after the load/transfer is complete.

        Args:
            request (Request): the request object.
            blocks (KVCacheBlocks): the blocks allocated for the request.
            num_external_tokens (int): the number of tokens that will be
                loaded from the external KV cache.
        """
        # NOTE: `blocks` comes from kv_cache_manager.get_blocks(request_id),
        # which returns ALL blocks for the request (not just newly allocated).
        # This function may be called twice for async-load requests:
        #   1st call: blocks = initial allocation (APC + fresh)
        #   2nd call: blocks = all blocks
        #  (initial + newly allocated for remaining tokens)
        # We must only append the NEW blocks beyond what's already tracked
        # to avoid duplication, which would corrupt the store path's block indexing.
        tracker = self._get_request_tracker(request.request_id)
        block_ids = blocks.get_block_ids() or ()

        # Only append blocks beyond what's already tracked, per engine group.
        existing_counts = tracker.num_allocated_blocks()
        new_block_ids: list[list[int]] = []
        for engine_group_idx, group_blocks in enumerate(block_ids):
            existing = existing_counts.get(engine_group_idx, 0)
            new_block_ids.append(list(group_blocks[existing:]))
        if any(new_block_ids):
            tracker.append_block_ids(
                tuple(new_block_ids), self._mamba_relocation_window
            )

        # Update the state of the tracker
        if tracker.state == LMCacheMPRequestState.BYPASS_LMCACHE:
            # Returning zero external tokens admitted this request for local
            # computation.  Once vLLM publishes that allocation, normal READY
            # tracking (including later stores) can resume.
            tracker.state = LMCacheMPRequestState.READY
            return

        condition = num_external_tokens > 0 and tracker.needs_retrieve()
        if tracker.state == LMCacheMPRequestState.PREFETCHING:
            # If need to retrieve, change to WAITING_FOR_LOAD
            # Otherwise, change to READY
            tracker.state = (
                LMCacheMPRequestState.WAITING_FOR_LOAD
                if condition
                else LMCacheMPRequestState.READY
            )
            # Clean up lookup future in scheduler adapter
            self.scheduler_adapter.cleanup_lookup_result(request.request_id)

            # Free locks on chunks that vLLM already computed and won't
            # retrieve from LMCache.
            if tracker.num_lmcache_hit_tokens > 0:
                if not condition:
                    # No retrieve needed — free ALL locked chunks
                    free_end = tracker.num_lmcache_hit_tokens
                else:
                    # Note(Roy): Boundary misalignment between vLLM blocks and LMCache
                    # blocks is handled in free_lookup_locks. It makes sure that if
                    # the last vLLM computed block ends in the middle of a LMCache
                    # block, the end LMCache block is not freed (i.e., floor division)
                    # since it will still be needed by vLLM and such block's lock will
                    # be freed by vLLM's retrieve.
                    free_end = tracker.num_vllm_hit_tokens

                if free_end > 0:
                    self.scheduler_adapter.free_lookup_locks(
                        token_ids=tracker.get_token_ids(),
                        start=0,
                        end=free_end,
                        request_id=request.request_id,
                        cache_salt=tracker.cache_salt,
                        request_configs=tracker.request_configs,
                    )
                    logger.debug(
                        "Free locks of tokens %d-%d since it is cached by vLLM.",
                        0,
                        free_end,
                    )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """
        Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        metadata = LMCacheMPConnectorMetadata()
        metadata.need_flush_before_forward = _has_preemption_reqs(scheduler_output)

        self._process_retrieve_requests(metadata)
        self._process_new_requests(scheduler_output, metadata)
        self._process_cached_requests(scheduler_output, metadata)

        if len(metadata) > 0:
            logger.debug("Final connector metadata: %s", metadata)

        # Report block allocation deltas to LMCache for observability
        # >>> V090_LMCACHE_SKIP_ALLOC_REPORT BEGIN
        # Report block allocation deltas to LMCache for observability unless skipped
        # (VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT=1 avoids copying millions of token
        # IDs and encoding them over ZMQ on every warm 120K wave).
        if os.environ.get("VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT", "0").strip() != "1":
            self._report_block_allocation_deltas(scheduler_output)
        # <<< V090_LMCACHE_SKIP_ALLOC_REPORT END

        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """
        if not self.lazy_offload:
            return
        if not self._gpu_block_pool:
            raise ValueError("Lazy offload is enabled but gpu block pool is not binded")
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, LMCacheMPWorkerMetadata):
            return
        for req_id, count in meta.completed_store_requests.items():
            if self.scheduler_adapter.update_pending_store_count(req_id, count):
                gpu_block_ids = self._pending_store.get_request_gpu_block_ids(req_id)
                self._gpu_block_pool.free_blocks(
                    [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
                )
                self._pending_store.remove_request_gpu_block_ids(req_id)
                self.scheduler_adapter.end_session(req_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called exactly once when a request has finished, before its blocks are
        freed.

        The connector may assumes responsibility for freeing the blocks
        asynchronously by returning True.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """

        params: dict[str, Any] | None = getattr(request, "kv_transfer_params", None)
        return_params: dict[str, Any] | None = {} if params is not None else None

        if (
            params is not None
            and return_params is not None
            and "cached_token_stats" in params
        ):
            request_tracker = self._get_request_tracker(request.request_id)
            num_vllm = request_tracker.num_vllm_hit_tokens
            num_lmcache = request_tracker.num_lmcache_hit_tokens
            return_params["cached_token_stats"] = {
                "num_vllm_cached_tokens": num_vllm,
                "num_lmcache_cached_tokens": num_lmcache,
                "num_lmcache_extra_cached_tokens": max(0, num_lmcache - num_vllm),
            }

        # Clean up request tracker to prevent memory leak
        self._cleanup_request_tracker(request.request_id)

        # have not been offloaded, the touch operation in end_session is incorrect
        # Notify LMCache to end the session for this request
        # >>> LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:skip_end_session BEGIN
        # Track #1a: short-circuited requests never created a lookup session on the
        # LMCache server; skip end_session to avoid redundant ZMQ RPCs and warnings.
        _sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
        if _sc_reqs is not None and request.request_id in _sc_reqs:
            _sc_reqs.discard(request.request_id)
        else:
            self.scheduler_adapter.end_session(request.request_id)
        # <<< LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:skip_end_session END
        # Drop lookup state for a request aborted before its lookup was
        # consumed (update_state_after_alloc never ran for it).
        self.scheduler_adapter.cleanup_lookup_result(request.request_id)

        if self.lazy_offload:
            self._pending_store.mark_req_finished(request.request_id)
            return False, (return_params or None)
        return True, (return_params or None)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """HMA request-finished entry point; cleanup is request-id based."""
        return self.request_finished(request, block_ids[0] if block_ids else [])

    def take_events(self) -> Iterable["KVCacheEvent"]:
        """
        Take the KV cache events from the connector.

        Yields:
            New KV cache events since the last call.
        """
        return ()

    def has_pending_push_work(self) -> bool:
        """Return whether vLLM should keep stepping for pending push work.

        Returns:
            True when scheduler-side lazy offload has submitted stores waiting
            for worker completion. Queued stores are intentionally excluded:
            they require a model-token step for submission and cannot progress
            during a connector-only step. Non-lazy mode uses vLLM's normal
            delayed-free path and does not need this keepalive.
        """
        if self.role != KVConnectorRole.SCHEDULER or not self.lazy_offload:
            return False

        pending_store = getattr(self, "_pending_store", None)
        return pending_store is not None and pending_store.has_inflight_store_work()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        """Defer to vLLM; a connector preference is unsafe for now.

        Connector preferences outrank the default in vLLM's layout
        resolution, but backends that assume a layout without declaring it
        via ``supported_kv_cache_layouts`` (e.g. the DeepSeek V4 sparse
        attention, which hardcodes NHD) silently read a pool laid out
        differently. LMCache handles every resolved layout, so express no
        preference until such backends declare theirs.
        """
        return None

    def get_finished_count(self) -> int | None:
        """
        Get the count of requests expected to complete send/receive operations
        via this connector. This method is used to initialize the
        KVOutputAggregator, overwriting the default world_size.

        Returns:
            int: expected sending or receiving completion count.
        """
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> "KVConnectorStats | None":
        """
        KVConnectorStats resolution method. This method allows dynamically
        registered connectors to return their own KVConnectorStats object,
        which can implement custom aggregation logic on the data dict.
        """
        return None

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "KVConnectorPromMetrics | None":
        """
        Create a KVConnectorPromMetrics subclass which should register
        per-connector Prometheus metrics and implement observe() to
        expose connector transfer stats via Prometheus.
        """
        return None

    ##############################
    # Helper functions
    ##############################
    def _process_retrieve_requests(
        self,
        metadata: LMCacheMPConnectorMetadata,
    ) -> None:
        lmcache_tokens_per_chunk = self.scheduler_adapter.lmcache_tokens_per_chunk

        for request_tracker in self.request_trackers.values():
            if request_tracker.state != LMCacheMPRequestState.WAITING_FOR_LOAD:
                continue
            r_metadata = LMCacheMPRequestMetadata.GetRetrieveMetadata(
                request_tracker,
                lmcache_tokens_per_chunk,
                group_tokens_per_block=self._group_tokens_per_block,
            )
            if r_metadata is not None:
                metadata.add_request_metadata(r_metadata)
            request_tracker.state = LMCacheMPRequestState.READY

    def _process_new_requests(
        self,
        scheduler_output: SchedulerOutput,
        metadata: LMCacheMPConnectorMetadata,
    ) -> None:
        lmcache_tokens_per_chunk = self.scheduler_adapter.lmcache_tokens_per_chunk

        for new_request in scheduler_output.scheduled_new_reqs:
            request_tracker = self._get_request_tracker(new_request.req_id)

            num_new_tokens = scheduler_output.num_scheduled_tokens[new_request.req_id]
            request_tracker.increase_num_scheduled_tokens(num_new_tokens)

            r_meta = LMCacheMPRequestMetadata.GetStoreMetadata(
                request_tracker,
                lmcache_tokens_per_chunk,
                self._group_tokens_per_block,
            )
            if r_meta is not None:
                # In lazy_offload mode, add to pending queue instead of immediate store
                if self.lazy_offload:
                    self._pending_store.add(r_meta)
                else:
                    metadata.add_request_metadata(r_meta)
        # if scheduler_output.total_num_scheduled_tokens is 0,
        # vllm `gpu_model_runner` will call `kv_connector_no_forward`
        # in `execute_model`, which will result in lose some store ops.
        # So we only trigger lazy offload when
        # scheduler_output.total_num_scheduled_tokens > 0
        if scheduler_output.total_num_scheduled_tokens:
            self._process_lazy_offload_store_requests(metadata)

    def _process_cached_requests(
        self,
        scheduler_output: SchedulerOutput,
        metadata: LMCacheMPConnectorMetadata,
    ) -> None:
        lmcache_tokens_per_chunk = self.scheduler_adapter.lmcache_tokens_per_chunk

        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed_req_ids = getattr(cached_reqs, "resumed_req_ids", ()) or ()
        for idx, request_id in enumerate(cached_reqs.req_ids):
            request_tracker = self._get_request_tracker(request_id)

            # Update block ids
            new_block_ids = cached_reqs.new_block_ids[idx] or ()
            if request_id not in resumed_req_ids:
                request_tracker.append_block_ids(
                    new_block_ids, self._mamba_relocation_window
                )

            # Use the incremental num_scheduled_tokens to
            # stay consistent with _process_new_requests.
            num_new_tokens = scheduler_output.num_scheduled_tokens[request_id]
            request_tracker.increase_num_scheduled_tokens(num_new_tokens)

            r_meta = LMCacheMPRequestMetadata.GetStoreMetadata(
                request_tracker,
                lmcache_tokens_per_chunk,
                self._group_tokens_per_block,
            )

            if r_meta is not None:
                # In lazy_offload mode, add to pending queue instead of immediate store
                if self.lazy_offload:
                    self._pending_store.add(r_meta)
                else:
                    metadata.add_request_metadata(r_meta)
        # if scheduler_output.total_num_scheduled_tokens is 0,
        # vllm `gpu_model_runner` will call `kv_connector_no_forward`
        # in `execute_model`, which will result in lose some store ops.
        # So we only trigger lazy offload when
        # scheduler_output.total_num_scheduled_tokens > 0
        if scheduler_output.total_num_scheduled_tokens:
            self._process_lazy_offload_store_requests(metadata)

    def _process_lazy_offload_store_requests(
        self, metadata: LMCacheMPConnectorMetadata
    ):
        if not self.lazy_offload:
            return

        if not self._gpu_block_pool:
            raise ValueError("Lazy offload is enabled but no GPU block pool is bound")

        # Each item aggregates store metadata for one request. Chunked prefill
        # or the scheduler's ``max-num-batched-tokens`` limit can schedule one
        # request multiple times, with each metadata entry containing only that
        # scheduling pass's blocks.
        for item in self._pending_store.pop_items_for_offload():
            request_id = item.request_id
            for meta, old_block_hashes in item.metadatas:
                gpu_block_ids = list(old_block_hashes.keys())
                self._gpu_block_pool.touch(
                    [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
                )
                new_block_hashes = {
                    bid: self._gpu_block_pool.blocks[bid].block_hash
                    for bid in gpu_block_ids
                }
                if old_block_hashes == new_block_hashes:
                    # remove block hashes and free blocks until store is done
                    metadata.add_request_metadata(meta)
                    self._pending_store.update_request_gpu_block_ids(
                        request_id, gpu_block_ids
                    )
                else:
                    logger.warning(
                        "Part block hashes mismatch for request %s, skip it",
                        request_id,
                    )
                    self._gpu_block_pool.free_blocks(
                        [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
                    )
                    break

    def _report_block_allocation_deltas(
        self,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Gather per-request block allocation deltas and report to LMCache.

        For new requests: all allocated_block_ids and token_ids are new.
        For cached requests: only newly appended block_ids and token_ids.
        The L0 allocation telemetry is flat today, so HMA reports engine group 0.
        """
        records: list[RequestAllocationRecord] = []

        # New requests: send all tokens covering all allocated blocks so
        # the L0 metrics subscriber can correctly map each block to its
        # actual token content (not just the newly-scheduled slice).
        for new_request in scheduler_output.scheduled_new_reqs:
            tracker = self.request_trackers.get(new_request.req_id)
            if tracker is None:
                continue
            primary_block_ids = tracker.allocated_block_ids.get(
                self._primary_group_idx, []
            )
            num_blocks = len(primary_block_ids)
            total_tokens = (
                num_blocks * self._group_tokens_per_block[self._primary_group_idx]
            )
            records.append(
                RequestAllocationRecord(
                    req_id=new_request.req_id,
                    new_block_ids=list(primary_block_ids),
                    new_token_ids=tracker.get_token_ids()[:total_tokens],
                )
            )

        # Cached requests: only the newly added blocks and their full
        # token content.  We send all tokens covered by the new blocks
        # (not just the tokens scheduled this step) so the L0 subscriber
        # can correctly identify block content.
        cached_reqs = scheduler_output.scheduled_cached_reqs
        for idx, request_id in enumerate(cached_reqs.req_ids):
            # The L0 subscriber works on the primary (group 0) block-id list.
            new_group_block_ids = cached_reqs.new_block_ids[idx]
            new_block_ids = (
                new_group_block_ids[self._primary_group_idx]
                if new_group_block_ids
                else []
            )
            if not new_block_ids:
                continue
            tracker = self.request_trackers.get(request_id)
            if tracker is None:
                continue
            # The new blocks sit at the end of the request's block list.
            # Compute the token range they cover.
            total_blocks = len(
                tracker.allocated_block_ids.get(self._primary_group_idx, [])
            )
            num_new_blocks = len(new_block_ids)
            tokens_per_block = self._group_tokens_per_block[self._primary_group_idx]
            start_token = (total_blocks - num_new_blocks) * tokens_per_block
            end_token = total_blocks * tokens_per_block
            new_token_ids = tracker.get_token_ids()[start_token:end_token]
            records.append(
                RequestAllocationRecord(
                    req_id=request_id,
                    new_block_ids=new_block_ids,
                    new_token_ids=new_token_ids,
                )
            )

        if records:
            self.scheduler_adapter.report_block_allocations(records)

    def _get_request_tracker(self, request_id: str) -> LMCacheMPRequestTracker:
        assert request_id in self.request_trackers, (
            f"Request tracker for request_id {request_id} not found. "
        )
        return self.request_trackers[request_id]

    def _get_or_create_request_tracker(
        self, request: "Request"
    ) -> LMCacheMPRequestTracker:
        request_id = request.request_id
        # Remove the old trackers that is created before the preemption
        if (
            request.status == RequestStatus.PREEMPTED
            and request_id in self.request_trackers
        ):
            tracker = self.request_trackers[request_id]

            # NOTE: since this function may be called multiple times
            # for a single request (because get_num_new_matched_tokens
            # may be called multiple times) for the same request, we
            # will only do the remove if the tracker is not in the "fresh"
            # state, i.e., PREFETCHING
            if tracker.state != LMCacheMPRequestState.PREFETCHING:
                self.request_trackers.pop(request_id)

        if request_id not in self.request_trackers:
            new_tracker = LMCacheMPRequestTracker(request)
            self.request_trackers[request_id] = new_tracker
        return self.request_trackers[request_id]

    def _cleanup_request_tracker(self, request_id: str) -> None:
        """
        Clean up request tracker and associated lookup future for a request.
        This should be called when a request is finished to prevent memory leak.
        """
        # Clean up request tracker
        if self.request_trackers.pop(request_id, None):
            logger.debug(
                "[KVConnector] Cleaned up request_tracker for request %s",
                request_id,
            )
