# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import dataclasses
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVCommit, DiffusionKVMetadata
from vllm_omni.diffusion.diffusion_kv.streaming import StreamingKVConfig
from vllm_omni.diffusion.distributed.member_batch import ExecutionBatch
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import cfg_step_replicas
from vllm_omni.diffusion.models.interface import supports_step_execution
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput, KVPrefetchJob
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, StepRequestState
from vllm_omni.experimental.ar_diffusion.capability import (
    AR_DIFFUSION_REQUEST_REJECTED_ERROR_TYPE,
    ARDiffusionKVCacheSpec,
    ARDiffusionRequestAdmission,
    ARDiffusionRequestRejectedError,
    SupportsARDiffusionNoisyKV,
    SupportsARDiffusionPipeline,
    SupportsARDiffusionRequestAdmission,
    SupportsARDiffusionWarmup,
    SupportsNoisyKVSchedule,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVState
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import visible_window_blocks
from vllm_omni.experimental.ar_diffusion.kv_cache.reservation import KVExecutionRequest, KVReservationTarget
from vllm_omni.experimental.ar_diffusion.kv_cache.scheduling import ARKVSchedule, NoisyKVSchedule, request_session
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.request_binding import kv_request_binding
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import MultipleOf

logger = init_logger(__name__)


def _is_legal_paging_size(supported: Sequence[int | Any], size: int) -> bool:
    """Whether the kernel accepts ``size`` as a paging unit."""
    return size > 0 and any(size == entry if isinstance(entry, int) else size % entry.base == 0 for entry in supported)


def paging_block_size(tokens_per_frame: int, supported: Sequence[int | MultipleOf] | None = None) -> int:
    """Choose the paging unit, which is not the eviction unit.

    AR-Diffusion evicts by frame; the attention kernel tiles by a fixed number
    of tokens. Using the frame as the block binds every output resolution to
    that kernel constraint, so the resolutions that run today do so by
    arithmetic accident -- and the LingBot World v2 checkpoint's own default
    832x480 is not one of them:

        (480/16) x (832/16) = 30 x 52 = 1560 tokens per frame, 1560 % 16 = 8

    A frame that is already a legal block stays one, so every resolution that
    works today keeps precisely the paging it has now. Anything else pages at
    the finest legal unit, which costs a longer block table and gives back the
    rounding waste of a block one whole frame wide -- at 832x480 that block is
    over a gigabyte.

    What counts as legal is asked, not assumed. ``supported`` carries vLLM's
    own vocabulary: a plain int is that exact size, ``MultipleOf(b)`` is any
    positive multiple of ``b``. The kernels AR-Diffusion reaches agree on
    multiples of 16, but others in the same tree do not -- ``hpc_attn`` takes
    only 64, and FlashInfer offers pages of 128 and up on Blackwell alone. A
    constant here would be a silently wrong block size on the first machine
    whose kernel differs, and a wrong block size is not an error: it is a
    kernel reading tokens that were never written.
    """
    if supported is None:
        # Imported here, not at module scope: paged_attention registers a
        # custom op on import, and the tests that pop it from sys.modules to
        # re-import it depend on nothing else holding it first.
        from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import supported_kernel_block_sizes

        supported = supported_kernel_block_sizes()
    if not supported:
        raise ValueError("The attention kernel advertises no legal block size.")

    legal = partial(_is_legal_paging_size, supported)

    if legal(tokens_per_frame):
        return tokens_per_frame
    finest = min(entry if isinstance(entry, int) else entry.base for entry in supported)
    if not legal(finest):
        raise ValueError(f"No legal paging unit among {supported!r}.")
    return finest


def resolve_ar_diffusion_kv_config(od_config: OmniDiffusionConfig) -> ARDiffusionKVConfig:
    """Resolve optional deployment overrides and enable AR-Diffusion KV."""
    raw = getattr(od_config, "ar_diffusion_kv_config", None)
    if raw is None:
        model_config = getattr(od_config, "model_config", None)
        if isinstance(model_config, dict):
            raw = model_config.get("ar_diffusion_kv_config")
    if isinstance(raw, ARDiffusionKVConfig):
        return dataclasses.replace(raw, enable=True)
    if isinstance(raw, dict):
        return ARDiffusionKVConfig(**{**raw, "enable": True})
    return ARDiffusionKVConfig(enable=True)


_SP_FAST_PATH_PAGE = 160


def _require_sp_fast_path_page(od_config: OmniDiffusionConfig, *, block_size: int, superpage_tokens: int) -> None:
    """Refuse to serve an SP fast path whose KV pages its kernel will not take.

    The SM90 kernel is dispatched only on 160-token superpages; on any other
    page the stage would run the FlashAttention path while configured, and
    quantized, for the fast one. Takes the resolved values the cache is about
    to be built with, so a mismatch fails before the pools are allocated.
    """
    model_config = getattr(od_config, "model_config", None)
    if not isinstance(model_config, dict):
        return
    if model_config.get("lingbot_sp2_fast_path", model_config.get("lingbot_sp_fast_path", False)) is not True:
        return
    if superpage_tokens == block_size == _SP_FAST_PATH_PAGE:
        return
    raise RuntimeError(
        f"model_config.lingbot_sp_fast_path requires {_SP_FAST_PATH_PAGE}-token KV superpages, but this worker "
        f"resolved block_size={block_size} with superpage_tokens={superpage_tokens}. Set "
        f"ar_diffusion_kv_config.superpage_tokens={_SP_FAST_PATH_PAGE} and use a vLLM build whose FlashAttention "
        "resolves to FA3/FA4 on this GPU (FA2 disables superpages), or select a profile without the fast path, "
        'e.g. --stage-overrides \'{"0":{"lingbot_profile":"bf16_sp2"}}\'.'
    )


class ARDiffusionModelRunner(DiffusionModelRunner):
    """Manage AR sessions over the Worker backend's KV storage.

    The runner never inspects model internals. At load time it consumes an
    :class:`ARDiffusionKVCacheSpec`; during execution it binds a runner-owned
    :class:`ARDiffusionKVState` through the pipeline's context manager. Sessions
    persist across requests and end on explicit close, LRU eviction, or failed
    forward. A request with ``extra_args["reset"]`` releases the old session
    before executing with a fresh one.
    """

    _WARMUP_SID = "__ardiffusion_warmup__"
    _chunk_step_grouping = True
    uses_scheduler_kv_reservation = True

    def __init__(self, vllm_config: VllmConfig, od_config: OmniDiffusionConfig, device: torch.device) -> None:
        super().__init__(vllm_config, od_config, device)
        self.ar_diffusion_kv_config = resolve_ar_diffusion_kv_config(od_config)
        self.kv_cache: ARDiffusionKVCache | None = None
        self._ar_diffusion_capability: SupportsARDiffusionPipeline | None = None
        self._ar_diffusion_noisy_kv_capability: SupportsARDiffusionNoisyKV | None = None
        self._ar_diffusion_kv_cache_spec: ARDiffusionKVCacheSpec | None = None
        self._sessions: OrderedDict[str, ARDiffusionKVState] = OrderedDict()
        self._session_capacity = 0
        self._perf_e2e_times: list[float] = []
        # Wall-clock start of each request's in-flight stepwise chunk, so
        # ``_perf_e2e_times`` keeps one entry per AR block in both execution
        # modes instead of one entry per denoise step.
        self._stepwise_chunk_started: dict[str, float] = {}
        self._active_stepwise_request_id: str | None = None

    def streaming_kv_config(self, dp_rank: int | None) -> StreamingKVConfig | None:
        cache = self.kv_cache
        if cache is None:
            return None
        if cache.noisy is not None:
            if not isinstance(self.pipeline, SupportsNoisyKVSchedule):
                raise TypeError("Scheduler-managed Noisy KV requires ar_diffusion_kv_planner()")
            policy = NoisyKVSchedule(self.pipeline.ar_diffusion_kv_planner())
            return StreamingKVConfig(cache.manager.kv_cache_config, policy, cache.max_batch_size, dp_rank)
        spec = self._ar_diffusion_kv_cache_spec
        assert spec is not None

        def pages(prefill: int) -> int:
            if spec.segmented is not None:
                count = spec.segmented.retained_blocks(cache.block_size) + spec.segmented.pending_blocks(
                    cache.block_size
                )
            else:
                count = -(-(cache.spec.chunk_size * (cache.frames_per_block + prefill)) // cache.block_size)
                if spec.multi_block_rollout:
                    count += visible_window_blocks(
                        chunk_size=cache.spec.chunk_size,
                        block_size=cache.block_size,
                        sink_tokens=cache.spec.sink_chunks * cache.spec.chunk_size,
                        window_tokens=cache.spec.sliding_window,
                    )
            return count * cache.num_local_kv_branches

        window = ARKVSchedule(
            pages(0),
            pages(spec.prefill_frames),
            self._session_capacity,
            spec.multi_block_rollout or spec.segmented is not None,
            self.od_config.step_execution,
        )
        return StreamingKVConfig(cache.manager.kv_cache_config, window, dp_rank=dp_rank)

    def retained_kv(self, owner: str) -> tuple[int, ...]:
        state = self._sessions.get(owner)
        return tuple(state.resident_block_ids()) if state is not None else ()

    def kv_commits(self, metadata: dict[str, DiffusionKVMetadata]) -> dict[str, DiffusionKVCommit]:
        cache = self.kv_cache
        assert cache is not None
        commits = {}
        for rid, item in metadata.items():
            owner = item.owner_id
            assert owner is not None
            if cache.noisy is not None:
                table = cache.noisy.policy(owner).block_ids if owner in cache.cache_manager.sequences else ()
                admitted = True
            else:
                table = self.retained_kv(owner)
                # A rejected admission must not retire its proposed LRU victim.
                admitted = not self._kv_rejected and item.retiring_owner not in self._sessions
            commits[rid] = DiffusionKVCommit(
                rid, item.allocation_generation, owner, table, admitted, cache.noisy is None and owner in self._sessions
            )
        return commits

    def kv_execution_request(self, output: DiffusionSchedulerOutput) -> KVExecutionRequest:
        cache = self.kv_cache
        assert cache is not None
        config = cache.manager.kv_cache_config
        spec = self._ar_diffusion_kv_cache_spec
        assert spec is not None
        resident = frozenset(page for state in self._sessions.values() for page in state.resident_block_ids())
        (request_id,) = output.scheduled_request_ids
        owner = request_id
        frames = cache.frames_per_block
        reset = False
        if output.scheduled_new_reqs:
            req = output.scheduled_new_reqs[0].req
            frames += spec.prefill_frames
            if not self.od_config.step_execution or not req.use_step_execution:
                try:
                    owner, extra, tick = self._request_session(req)
                except ARDiffusionRequestRejectedError:
                    # Let normal admission produce its typed error without touching the old session.
                    return KVExecutionRequest(config, resident, (KVReservationTarget(request_id, 0),))
                reset = tick.reset if tick is not None else bool(extra.get("reset"))
        session = self._sessions.get(owner)
        reuse = reset or spec.multi_block_rollout or spec.segmented is not None
        if session is None and len(self._sessions) >= self._session_capacity:
            session = next(iter(self._sessions.values()))
            reuse = True
        reusable = tuple(session.resident_block_ids()) if reuse and session is not None else ()
        if spec.segmented is not None:
            count = spec.segmented.retained_blocks(cache.block_size) + spec.segmented.pending_blocks(cache.block_size)
        else:
            count = -(-(cache.spec.chunk_size * frames) // cache.block_size)
            if spec.multi_block_rollout:
                count += visible_window_blocks(
                    chunk_size=cache.spec.chunk_size,
                    block_size=cache.block_size,
                    sink_tokens=cache.spec.sink_chunks * cache.spec.chunk_size,
                    window_tokens=cache.spec.sliding_window,
                )
        target = KVReservationTarget(request_id, cache.num_local_kv_branches * count, reusable)
        return KVExecutionRequest(config, resident, (target,))

    @contextmanager
    def bind_diffusion_kv_metadata(
        self, metadata: dict[str, DiffusionKVMetadata], requests: Sequence[OmniDiffusionRequest]
    ) -> Iterator[None]:
        """Install only the Scheduler's physical IDs for the duration of this call."""
        cache = self.kv_cache
        assert cache is not None
        self._kv_rejected = False
        window = cache.manager.coordinator.single_type_managers[0]
        pages = cache.manager.block_pool.blocks
        bindings = {req.request_id: kv_request_binding(req) for req in requests} if cache.noisy is not None else {}
        tables = {}
        installed = cache.diffusion_kv_backend.install_block_tables(
            metadata, num_blocks=len(pages), block_size=cache.spec.block_size
        )
        if cache.noisy is None:
            (item,) = metadata.values()
            expected = item.request_id
            if requests and not (self.od_config.step_execution and requests[0].use_step_execution):
                try:
                    expected = request_session(requests[0])[0]
                except ARDiffusionRequestRejectedError:
                    # The pipeline returns the typed rejection before admission.
                    pass
            if item.owner_id is not None and item.owner_id != expected:
                raise ValueError("AR KV owner mismatch")
            if (
                item.owner_id is not None
                and self.retained_kv(item.retiring_owner or expected) != item.retained_block_ids
            ):
                raise ValueError("AR KV history differs from the Scheduler table")
        for request_id, ids in installed.items():
            owner = request_id
            if cache.noisy is not None:
                binding = bindings[request_id]
                owner = binding.owner
                if metadata[request_id].owner_id not in (None, owner):
                    raise ValueError("Noisy KV owner mismatch")
                if not binding.reset and owner in cache.cache_manager.sequences:
                    if cache.noisy.policy(owner).block_ids != tuple(ids):
                        raise ValueError("Noisy KV continuation does not match the reserved table")
            tables[owner] = deque(pages[i] for i in ids)
        if cache.noisy is not None:
            window.reserved_blocks = tables
        else:
            # A single AR execution can create many branch and segment adapters.
            (window.reserved_blocks,) = tables.values()
        try:
            yield
        finally:
            window.reserved_blocks = None

    def discard_execution_kv(self, request_ids: Sequence[str], requests: Sequence[OmniDiffusionRequest]) -> None:
        """Discard only the histories touched by an incomplete distributed execution."""
        if self.od_config.step_execution and (not requests or requests[0].use_step_execution):
            self.release_step_requests(request_ids)
        else:
            for req in requests:
                if self.kv_cache is not None and self.kv_cache.noisy is not None:
                    self.release_noisy_kv(kv_request_binding(req).owner)
                else:
                    self.close_session(self._request_session(req)[0])

    @staticmethod
    def _require_capability(pipeline: object) -> SupportsARDiffusionPipeline:
        if not isinstance(pipeline, SupportsARDiffusionPipeline):
            raise TypeError(
                "ARDiffusionEngine requires the loaded pipeline to implement "
                "SupportsARDiffusionPipeline: ar_diffusion_kv_cache_spec(), "
                "bind_ar_diffusion_state(), reset_ar_diffusion_session(), and "
                "close_ar_diffusion_session(). Select the default DiffusionEngine "
                "or add an explicit AR-Diffusion capability adapter to the model."
            )
        return pipeline

    def close_weight_runtime(self) -> None:
        """Release sessions while the old pipeline and its KV pools are still available."""
        try:
            for session_id in tuple(self._sessions):
                self._release_session(session_id, reset_model=False, reason="unload", suppress_errors=True)
        finally:
            if self.kv_cache is not None:
                self.kv_cache.close()
            self._ar_diffusion_capability = None
            self._ar_diffusion_noisy_kv_capability = None
            self._ar_diffusion_kv_cache_spec = None
            self.kv_cache = None
            self._session_capacity = 0
            self._active_stepwise_request_id = None
            self._stepwise_chunk_started.clear()
            super().close_weight_runtime()

    def load_model(
        self,
        memory_pool_context_fn: Callable[[str], AbstractContextManager[Any]] | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
        initialize_lora: Callable[[], None] | None = None,
        memory_pools: Any | None = None,
    ) -> None:
        super().load_model(
            memory_pool_context_fn=memory_pool_context_fn,
            load_format=load_format,
            custom_pipeline_name=custom_pipeline_name,
            initialize_lora=initialize_lora,
            memory_pools=memory_pools,
        )
        if self.pipeline is None:
            return
        self._preallocate_kv_cache()
        # The rollout warmup exists for CUDA graph capture, but a pipeline may
        # also want it in eager mode (first-request kernel selection, lazy
        # allocations); ``ar_diffusion_warmup_eager`` opts in.
        warmup_eager = bool(getattr(self.pipeline, "ar_diffusion_warmup_eager", False))
        if self.ar_diffusion_kv_config.warmup_cudagraph and (not self.od_config.enforce_eager or warmup_eager):
            self._warmup_ar_rollout()

    def _available_memory_bytes(self) -> int:
        if self.device is None:
            raise RuntimeError("AR-Diffusion KV preallocation requires an initialized device")
        return current_omni_platform.get_free_memory(torch.device(self.device))

    @staticmethod
    def _segmented_all_rank_min(value: int) -> int:
        """Agree on segmented allocation admission before a model collective."""
        if not torch.distributed.is_initialized():
            return value
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        group = get_sp_group()
        if group.world_size == 1:
            return value
        vote = torch.tensor(value, dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
        return int(vote.item())

    def _agree_segmented_allocation(self, successful: bool) -> bool:
        return bool(self._segmented_all_rank_min(int(successful)))

    def _stage_config(self) -> dict:
        raw = getattr(self.od_config, "ar_diffusion_stage_config", None)
        if raw is None:
            model_config = getattr(self.od_config, "model_config", None)
            if isinstance(model_config, dict):
                raw = model_config.get("ar_diffusion_stage_config")
        return dict(raw) if isinstance(raw, dict) else {}

    def _preallocate_noisy_kv(
        self, capability: SupportsARDiffusionNoisyKV, *, available_bytes: int | None = None
    ) -> None:
        """Allocate the Noisy KV pool. Does not select how requests are executed."""
        if self.ar_diffusion_kv_config.superpage_tokens:
            raise ValueError("superpage_tokens is incompatible with noisy KV")
        spec = capability.ar_diffusion_noisy_kv_spec()
        stage_cfg = self._stage_config()
        step_replicas = cfg_step_replicas(stage_cfg)
        pp_world = int(getattr(getattr(self.od_config, "parallel_config", None), "pipeline_parallel_size", 1) or 1)
        if step_replicas < 1 or pp_world % step_replicas != 0:
            raise ValueError(f"pipeline_parallel_size={pp_world} must be divisible by step_replicas={step_replicas}")
        layer_groups = pp_world // step_replicas
        max_batch_size = int(stage_cfg.get("max_batch_size", 1) or 1)
        self._ar_diffusion_noisy_kv_capability = capability
        avail = self._available_memory_bytes() if available_bytes is None else available_bytes
        layer_offset = int(getattr(getattr(self.pipeline, "transformer", None), "start_layer", 0) or 0)
        self.kv_cache = ARDiffusionKVCache.for_noisy(
            spec,
            dtype=self.od_config.dtype,
            device=self.device,
            max_batch_size=max_batch_size,
            gpu_memory_fraction=float(stage_cfg.get("gpu_memory_fraction", 1.0)),
            available_bytes=avail,
            layer_offset=layer_offset,
            kv_backend=self.diffusion_kv_backend,
        )
        logger.info(
            "AR-Diffusion noisy KV: capacity=%d reserved_bytes=%d layers=%d H=%d G=%d R=%d S=%d planes=%d",
            self.kv_cache.capacity,
            self.kv_cache.reserved_bytes,
            spec.num_layers,
            spec.max_history_chunks,
            layer_groups,
            max_batch_size,
            step_replicas,
            spec.num_planes,
        )

    def _preallocate_kv_cache(self, *, available_bytes: int | None = None) -> None:
        """Build pools solely from the pipeline capability and runner config."""
        if bool(getattr(self.od_config, "step_execution", False)) and not supports_step_execution(self.pipeline):
            raise ValueError(
                "ARDiffusionModelRunner currently supports request-mode execution only; "
                "step_execution=True would bypass per-request AR session binding."
            )
        self.ar_diffusion_kv_config = resolve_ar_diffusion_kv_config(self.od_config)
        # Which pool to build. Request vs step execution is chosen by the caller.
        if isinstance(self.pipeline, SupportsARDiffusionNoisyKV):
            self._preallocate_noisy_kv(self.pipeline, available_bytes=available_bytes)
            return
        max_num_seqs = int(getattr(self.od_config, "max_num_seqs", 1) or 1)
        if max_num_seqs > 1:
            raise ValueError(
                "AR-Diffusion paged KV supports max_num_seqs=1 (single-sequence "
                f"rollouts); got max_num_seqs={max_num_seqs}."
            )
        capability = self._require_capability(self.pipeline)
        if bool(getattr(self.pipeline, "supports_request_batch", False)):
            raise ValueError(
                "ARDiffusionModelRunner currently supports one request at a time; "
                "request-batch execution would bypass per-request AR session binding."
            )
        spec = capability.ar_diffusion_kv_cache_spec()
        if not isinstance(spec, ARDiffusionKVCacheSpec):
            raise TypeError(
                f"ar_diffusion_kv_cache_spec() must return ARDiffusionKVCacheSpec, got {type(spec).__name__}"
            )

        config = dataclasses.replace(
            self.ar_diffusion_kv_config,
            chunk_size=spec.tokens_per_frame,
            window_chunks=self.ar_diffusion_kv_config.window_chunks or spec.window_frames,
            sink_chunks=self.ar_diffusion_kv_config.sink_chunks or spec.sink_frames,
            reset_at_boundary=self.ar_diffusion_kv_config.reset_at_boundary or spec.reset_at_boundary,
        )
        self.ar_diffusion_kv_config = config
        self._ar_diffusion_capability = capability
        self._ar_diffusion_kv_cache_spec = spec
        memory_bytes = self._available_memory_bytes() if available_bytes is None else available_bytes
        if spec.segmented is not None:
            memory_bytes = self._segmented_all_rank_min(memory_bytes)
        block_size = paging_block_size(spec.segmented.block_size if spec.segmented else spec.tokens_per_frame)
        visibility_block_size = block_size
        if config.superpage_tokens:
            from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import _resolve_fa_version

            page = config.superpage_tokens
            if (
                page > 0
                and page % block_size == 0
                and paging_block_size(page) == page
                and _resolve_fa_version(spec.head_size) in (3, 4)
            ):
                block_size = page
            else:
                logger.warning(
                    "Disabling superpage_tokens=%s: requires legal pages divisible by %s and FA3/FA4", page, block_size
                )
                config = dataclasses.replace(config, superpage_tokens=0)
                self.ar_diffusion_kv_config = config
        _require_sp_fast_path_page(self.od_config, block_size=block_size, superpage_tokens=config.superpage_tokens)
        self.kv_cache = ARDiffusionKVCache(
            config,
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            dtype=self.od_config.dtype,
            block_size=block_size,
            visibility_block_size=visibility_block_size,
            max_model_len=spec.max_model_len,
            available_bytes=memory_bytes,
            kv_branches=spec.kv_branches,
            session_capacity=spec.session_capacity,
            cross_attention_lengths=spec.cross_attention_lengths,
            cross_attention_kv_heads=spec.cross_attention_kv_heads,
            frames_per_block=spec.frames_per_block,
            max_scratch_frames_per_branch=spec.max_scratch_frames_per_branch,
            max_scratch_tokens_per_branch=spec.max_scratch_tokens_per_branch,
            model_owned_state_bytes_per_session=spec.model_owned_state_bytes_per_session,
            segmented=spec.segmented,
            agree_staging_allocation=self._agree_segmented_allocation,
            device=self.device,
            kv_backend=self.diffusion_kv_backend,
        )
        self._sessions = cast(OrderedDict[str, ARDiffusionKVState], self.kv_cache.cache_manager.histories)
        self._session_capacity = self.kv_cache.session_capacity
        logger.info(
            "AR-Diffusion KV cache: blocks=%d layers=%d local_kv_heads=%d head_size=%d "
            "tokens/frame=%d frames/block=%d scratch-frames/branch=%d window=%d sink=%d kv_branches=%s cross=%s "
            "resident_capacity=%d requested_capacity=%d",
            self.kv_cache.num_blocks,
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_size,
            spec.tokens_per_frame,
            spec.frames_per_block,
            self.kv_cache.max_scratch_frames_per_branch,
            config.window_chunks,
            config.sink_chunks,
            [(kv_branch.name, kv_branch.local_index) for kv_branch in spec.kv_branches],
            {
                name: (length, spec.cross_attention_kv_heads.get(name, spec.num_kv_heads))
                for name, length in spec.cross_attention_lengths.items()
            },
            self._session_capacity,
            spec.session_capacity,
        )

    def _new_session_state(self, session_id: str) -> ARDiffusionKVState:
        if self.kv_cache is None or self._ar_diffusion_kv_cache_spec is None:
            raise RuntimeError("AR-Diffusion session requested before KV cache initialization")
        with ExitStack() as rollback:
            adapters = {}
            for kv_branch in self._ar_diffusion_kv_cache_spec.kv_branches:
                adapter = self.kv_cache.begin_request(f"ar::{session_id}::{kv_branch.name}")
                rollback.callback(self.kv_cache.release_history, adapter)
                adapters[kv_branch.name] = adapter
            state = ARDiffusionKVState(
                self.kv_cache,
                session_id,
                adapters,
                num_layers=self._ar_diffusion_kv_cache_spec.num_layers,
            )
            rollback.pop_all()
            return state

    def _release_session(
        self,
        session_id: str,
        *,
        reset_model: bool,
        reason: str,
        suppress_errors: bool = False,
    ) -> None:
        """One release path for reset, close, eviction, and failed forwards."""
        state = self._sessions.get(session_id)
        errors: list[Exception] = []
        if state is not None:
            try:
                assert self.kv_cache is not None
                self.kv_cache.cache_manager.release_history(session_id)
            except Exception as exc:  # noqa: BLE001 - notify the pipeline even if pool cleanup fails
                errors.append(exc)
        capability = self._ar_diffusion_capability
        if capability is not None:
            try:
                if reset_model:
                    capability.reset_ar_diffusion_session(session_id)
                else:
                    capability.close_ar_diffusion_session(session_id)
            except Exception as exc:  # noqa: BLE001 - preserve all lifecycle cleanup attempts
                errors.append(exc)
        # Noisy PP sessions share the same outer session_id; reset/close must drop them too.
        try:
            self.release_noisy_kv(session_id)
        except Exception as exc:  # noqa: BLE001 - preserve all lifecycle cleanup attempts
            errors.append(exc)
        logger.debug("AR-Diffusion released session=%s reason=%s", session_id, reason)
        if errors:
            if suppress_errors:
                logger.warning(
                    "AR-Diffusion session=%s cleanup after %s had %d error(s): %s",
                    session_id,
                    reason,
                    len(errors),
                    errors,
                )
            else:
                raise errors[0]

    def reset_session(self, session_id: str) -> None:
        """Release KV and notify the pipeline to reset model-owned state."""
        self._release_session(session_id, reset_model=True, reason="reset")

    def close_session(self, session_id: str) -> None:
        """Release KV and notify the pipeline to drop model-owned state."""
        self._release_session(session_id, reset_model=False, reason="close")

    def undo_last_segment(self, session_id: str, expected_chunk_index: int) -> int | None:
        undo = getattr(self._ar_diffusion_capability, "undo_last_ar_diffusion_segment", None)
        if not callable(undo):
            return None
        try:
            result = undo(session_id, expected_chunk_index, self._sessions.get(session_id))
            if result is not None:
                current_omni_platform.synchronize()
            return result
        except Exception:
            self._release_session(session_id, reset_model=False, reason="failed_undo", suppress_errors=True)
            raise

    def _get_or_create_session(self, session_id: str) -> ARDiffusionKVState:
        if self.kv_cache is None:
            raise RuntimeError("AR-Diffusion session requested before KV cache initialization")
        return self.kv_cache.cache_manager.get_or_create_history(
            session_id,
            lambda: self._new_session_state(session_id),
            capacity=self._session_capacity,
            evict=partial(self._release_session, reset_model=False, reason="lru_eviction"),
        )

    _request_session = staticmethod(request_session)

    @contextmanager
    def _bound_ar_session(
        self,
        session_id: str,
        *,
        description: str,
        synchronize: bool = True,
    ) -> Iterator[None]:
        """Bind runner-owned KV for one runner invocation and fail closed.

        The pipeline sees the state only inside this context. Execution failures
        release the session before propagating, so a later request cannot resume
        half-written pages. Side-effect-free admission rejections retain it.
        """
        capability = self._ar_diffusion_capability
        if capability is None:
            raise RuntimeError("AR-Diffusion capability missing after KV cache initialization")
        state = self._get_or_create_session(session_id)
        try:
            with capability.bind_ar_diffusion_state(session_id, state):
                yield
            if synchronize:
                current_omni_platform.synchronize()
                assert self.kv_cache is not None
                self.kv_cache.cache_manager.finish_request(session_id)
        except ARDiffusionRequestRejectedError:
            # Admission rejection is guaranteed to occur before any session or
            # KV mutation, so retain the paid-for history for a corrected retry.
            logger.info(
                "AR-Diffusion %s rejected at admission for session=%s; session state retained",
                description,
                session_id,
            )
            raise
        except Exception:
            self._release_session(
                session_id,
                reset_model=False,
                reason="forward_exception",
                suppress_errors=True,
            )
            logger.warning(
                "AR-Diffusion %s failed for session=%s; KV and model state were released",
                description,
                session_id,
            )
            raise

    def release_step_requests(self, request_ids: Sequence[str]) -> None:
        """Release cancelled AR sessions even when no execution wave follows.

        The base runner also retires completed states while the pipeline is
        still bound. Keep that session alive until ``execute_stepwise`` exits
        the binding and synchronizes; external cancellation arrives at the
        serialized worker-call boundary and can release it immediately.
        """
        super().release_step_requests(request_ids)
        if self.kv_cache is None:
            return
        for request_id in request_ids:
            if request_id == getattr(self, "_active_stepwise_request_id", None):
                continue
            self._stepwise_chunk_started.pop(request_id, None)
            if request_id in self._sessions:
                self._release_session(request_id, reset_model=False, reason="close", suppress_errors=True)

    def _release_scheduler_finished_sessions(self, scheduler_output: DiffusionSchedulerOutput) -> None:
        """Close sessions the scheduler retired, including aborted requests.

        This also covers schedulers that retire an aborted request without an
        explicit worker release call. Session ids equal request ids on this
        path, and tick sessions are keyed by their own ids, so the membership
        check leaves them untouched.
        """
        self.release_step_requests(getattr(scheduler_output, "finished_req_ids", None) or ())

    @staticmethod
    def _noisy_kv_id(req: OmniDiffusionRequest) -> tuple[str, bool, bool, bool]:
        """Return ``(kv_id, persist, reset, close)`` from request fields only.

        Shared by ``execute_model`` and ``execute_model_batch``. An explicit
        ``session_id`` is the pool key and may retain history across requests;
        otherwise the request id is ephemeral and blocks are released after
        the forward.
        """
        binding = kv_request_binding(req)
        return binding.owner, binding.persist, binding.reset, binding.close

    def release_noisy_kv(self, kv_id: str) -> None:
        """Drop retained Noisy PP blocks for ``kv_id`` via the cache owner."""
        cache = self.kv_cache
        if cache is None or cache.noisy is None:
            return
        cache.noisy.release_session(kv_id)
        logger.debug("AR-Diffusion released noisy KV id=%s", kv_id)

    def _bound_noisy_kv(self) -> AbstractContextManager[None]:
        """Bind the already-built Noisy KV pool for one mainline invocation."""
        capability = self._ar_diffusion_noisy_kv_capability
        cache = self.kv_cache
        if capability is None or cache is None or cache.noisy is None:
            raise RuntimeError("Noisy KV capability missing after initialization")
        state = NoisyKVState(cache)
        return capability.bind_ar_diffusion_noisy_kv(state)

    def _scheduled_noisy_kv_lifecycles(
        self, scheduler_output: DiffusionSchedulerOutput
    ) -> list[tuple[str, bool, bool, bool]]:
        """Collect ``(kv_id, persist, reset, close)`` for each scheduled new request."""
        entries: list[tuple[str, bool, bool, bool]] = []
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            req = getattr(new_req, "req", None)
            if req is None:
                continue
            entries.append(self._noisy_kv_id(req))
        return entries

    @staticmethod
    def _reject_duplicate_noisy_kv_sessions(entries: Sequence[tuple[str, bool, bool, bool]]) -> None:
        """Refuse a batch that schedules more than one request on the same pool key.

        Batch-wide ``reset`` / release runs before Pipeline walks requests in
        order. Two entries for session ``S`` (e.g. continue then ``reset``)
        would wipe ``S`` before the earlier request can read its history.
        Scheduler co-batching does not yet exclude same-session pairs; reject
        here until that landing exists.
        """
        seen: set[str] = set()
        dupes: set[str] = set()
        for kv_id, *_ in entries:
            if not kv_id:
                continue
            if kv_id in seen:
                dupes.add(kv_id)
            else:
                seen.add(kv_id)
        if dupes:
            raise ValueError(
                "Noisy KV batch schedules more than one request for the same "
                f"session id(s) {sorted(dupes)!r}; co-batching the same session "
                "is unsupported because reset/close run before per-request "
                "execution. Wait for the prior request to finish."
            )

    def _prepare_noisy_kv_lifecycles(self, entries: Sequence[tuple[str, bool, bool, bool]]) -> None:
        """Apply ``reset=True`` before bind — shared by single and batch entries."""
        for kv_id, _persist, reset, _close in entries:
            if kv_id and reset:
                self.release_noisy_kv(kv_id)

    def _finalize_noisy_kv_lifecycles(
        self,
        entries: Sequence[tuple[str, bool, bool, bool]],
        *,
        fail_closed: bool,
    ) -> None:
        """Release pool keys after success or on failure (same rules as ``execute_model``)."""
        if fail_closed:
            for kv_id in dict.fromkeys(kv_id for kv_id, *_ in entries if kv_id):
                self.release_noisy_kv(kv_id)
            return
        for kv_id, persist, _reset, close_session in entries:
            if kv_id and (close_session or not persist):
                self.release_noisy_kv(kv_id)

    def execute_model(
        self,
        req: OmniDiffusionRequest,
        kv_prefetch_job: KVPrefetchJob | None = None,
        diffusion_kv_metadata: DiffusionKVMetadata | None = None,
    ) -> DiffusionOutput:
        # KV assembly only. The pipeline's request forward chooses Cell execution.
        if self._ar_diffusion_noisy_kv_capability is not None:
            started = time.perf_counter()
            entries = [self._noisy_kv_id(req)]
            self._prepare_noisy_kv_lifecycles(entries)
            try:
                with self._bound_noisy_kv():
                    output = super().execute_model(
                        req, kv_prefetch_job=kv_prefetch_job, diffusion_kv_metadata=diffusion_kv_metadata
                    )
            except Exception:
                self._finalize_noisy_kv_lifecycles(entries, fail_closed=True)
                logger.warning(
                    "AR-Diffusion chunk forward failed for kv_id=%s; NoisyKV blocks were released fail-closed",
                    entries[0][0],
                )
                raise
            # Ephemeral requests and explicit close drop the pool key; a
            # persistent session_id leaves retained history for the outer owner.
            self._finalize_noisy_kv_lifecycles(entries, fail_closed=False)
            self._perf_e2e_times.append(time.perf_counter() - started)
            return output
        if self.kv_cache is None:
            return super().execute_model(
                req, kv_prefetch_job=kv_prefetch_job, diffusion_kv_metadata=diffusion_kv_metadata
            )
        capability = self._ar_diffusion_capability
        if capability is None:
            raise RuntimeError("AR-Diffusion capability missing after KV cache initialization")

        try:
            session_id, extra_args, tick = self._request_session(req)
        except ARDiffusionRequestRejectedError as exc:
            self._kv_rejected = True
            return DiffusionOutput.from_exception(exc)
        reset = tick.reset if tick is not None else bool(extra_args.get("reset", False))
        close_session = tick.close_session if tick is not None else bool(extra_args.get("close_session", False))
        started = time.perf_counter()
        admitted = False
        with ExitStack() as stack:

            def admit() -> None:
                nonlocal admitted
                if admitted:
                    raise RuntimeError(f"AR-Diffusion request for session {session_id!r} was already admitted")
                if reset:
                    self.reset_session(session_id)
                stack.enter_context(self._bound_ar_session(session_id, description="forward"))
                admitted = True

            if isinstance(capability, SupportsARDiffusionRequestAdmission):
                admission = ARDiffusionRequestAdmission(session_id, self.kv_cache.spec.chunk_size, admit)
                stack.enter_context(capability.bind_ar_diffusion_request_admission(admission))
            else:
                admit()
            output = super().execute_model(
                req, kv_prefetch_job=kv_prefetch_job, diffusion_kv_metadata=diffusion_kv_metadata
            )
        self._perf_e2e_times.append(time.perf_counter() - started)
        if not admitted:
            self._kv_rejected = True
            return output
        if getattr(output, "error", None):
            # The base runner serializes OmniClientError into DiffusionOutput,
            # including admission rejections that must retain the session.
            if output.error_type != AR_DIFFUSION_REQUEST_REJECTED_ERROR_TYPE:
                self._release_session(session_id, reset_model=False, reason="forward_error", suppress_errors=True)
        elif close_session:
            self.close_session(session_id)
        return output

    def execute_model_batch(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        od_config: OmniDiffusionConfig,
    ) -> BatchRunnerOutput:
        """Bind Noisy KV around the mainline batch entry when the pipeline declared it.

        Paged timeline KV stays single-sequence. Noisy KV uses the same
        reset / persist / close lifecycle as ``execute_model`` for every
        scheduled new request, but rejects duplicate session ids in one wave
        (batch-wide reset must not race earlier same-session history reads).
        This method does not pick a Cell executor.
        """
        if self._ar_diffusion_noisy_kv_capability is not None:
            # Fail-closed only for this wave's pool keys — never wipe unrelated sessions.
            entries = self._scheduled_noisy_kv_lifecycles(scheduler_output)
            # Reject before any batch-wide reset so a later same-session reset
            # cannot erase history needed by an earlier request in this wave.
            self._reject_duplicate_noisy_kv_sessions(entries)
            self._prepare_noisy_kv_lifecycles(entries)
            try:
                with self._bound_noisy_kv():
                    output = super().execute_model_batch(scheduler_output, od_config)
            except Exception:
                self._finalize_noisy_kv_lifecycles(entries, fail_closed=True)
                logger.warning(
                    "AR-Diffusion chunk batch failed; released NoisyKV for batch kv_ids=%s (other sessions kept)",
                    list(dict.fromkeys(kv_id for kv_id, *_ in entries if kv_id)),
                )
                raise
            self._finalize_noisy_kv_lifecycles(entries, fail_closed=False)
            return output
        raise RuntimeError(
            "ARDiffusionModelRunner does not support request-batch execution; use request mode with max_num_seqs=1."
        )

    def _step_execution_batch(self, states: Sequence[StepRequestState]) -> ExecutionBatch:
        batch = super()._step_execution_batch(states)
        return ExecutionBatch(
            tuple(
                dataclasses.replace(
                    member, kv_view=getattr(self, "_sessions", {}).get(member.request_id, member.kv_view)
                )
                for member in batch.members
            )
        )

    def execute_stepwise(self, scheduler_output: DiffusionSchedulerOutput) -> BatchRunnerOutput:
        """Bind runner-owned KV for one stepwise invocation, then inherit the step loop."""
        pipeline = getattr(self, "pipeline", None)
        if pipeline is None or not supports_step_execution(pipeline):
            raise RuntimeError(
                "ARDiffusionModelRunner does not support step execution; use request mode with step_execution=False."
            )
        if self.kv_cache is None:
            return super().execute_stepwise(scheduler_output)
        if self._ar_diffusion_capability is None:
            raise RuntimeError("AR-Diffusion capability missing after KV cache initialization")
        # Also retire sessions reported by the scheduler if no explicit worker
        # release call preceded this wave.
        self._release_scheduler_finished_sessions(scheduler_output)
        request_ids = list(getattr(scheduler_output, "scheduled_request_ids", ()))
        if not request_ids:
            return super().execute_stepwise(scheduler_output)
        if len(request_ids) != 1:
            raise RuntimeError(
                "AR-Diffusion step execution supports one request at a time; "
                f"got {len(request_ids)} scheduled requests."
            )
        if scheduler_output.scheduled_new_reqs and not scheduler_output.scheduled_new_reqs[0].req.use_step_execution:
            return super().execute_stepwise(scheduler_output)
        request_id = request_ids[0]
        session_id = request_id
        chunk_started = self._stepwise_chunk_started.setdefault(request_id, time.perf_counter())
        self._active_stepwise_request_id = request_id
        try:
            # Denoise steps inside one chunk need no device barrier; the chunk
            # boundary below is the meaningful one, and syncing per step would
            # cost one synchronize per denoise step instead of per AR block.
            with self._bound_ar_session(session_id, description="stepwise", synchronize=False):
                output = super().execute_stepwise(scheduler_output)
            runner_output = output.get_request_output(request_id)
            finished = bool(runner_output is not None and runner_output.finished)
            result = None if runner_output is None else runner_output.result
            errored = bool(result is not None and getattr(result, "error", None))
            chunk_emitted = result is not None or finished or errored
            if chunk_emitted:
                # The barrier is where an asynchronous device error surfaces, so
                # it must sit inside the same fail-closed scope as the step
                # itself rather than leave cleanup to the scheduler's next cycle.
                current_omni_platform.synchronize()
                if not errored:
                    assert self.kv_cache is not None
                    self.kv_cache.cache_manager.finish_request(session_id)
        except Exception:
            self._fail_closed_stepwise(request_id)
            raise
        finally:
            self._active_stepwise_request_id = None
        # One entry per emitted AR block keeps ``_perf_e2e_times`` comparable
        # with request mode, where one execute_model() is one block.
        if chunk_emitted:
            self._perf_e2e_times.append(time.perf_counter() - chunk_started)
            self._stepwise_chunk_started.pop(request_id, None)
        if finished or errored:
            self._release_session(
                session_id,
                reset_model=False,
                reason="forward_exception" if errored else "close",
                suppress_errors=True,
            )
        return output

    def _fail_closed_stepwise(self, request_id: str) -> None:
        """Drop everything a failed stepwise invocation left behind.

        A failure inside the step is already released by ``_bound_ar_session``;
        a failure at the chunk barrier happens after that context closed, so the
        session is still present and is released here.
        """
        self._stepwise_chunk_started.pop(request_id, None)
        state_cache = getattr(self, "state_cache", None)
        if isinstance(state_cache, dict):
            state_cache.pop(request_id, None)
        if request_id in self._sessions:
            self._release_session(request_id, reset_model=False, reason="forward_exception", suppress_errors=True)
            logger.warning(
                "AR-Diffusion stepwise chunk barrier failed for session=%s; KV and model state were released",
                request_id,
            )

    def _warmup_ar_rollout(self) -> None:
        """Run model-provided warmup requests, or safely skip when absent."""
        if self.kv_cache is None or self.pipeline is None:
            return
        if not isinstance(self.pipeline, SupportsARDiffusionWarmup):
            logger.info("AR-Diffusion pipeline provides no warmup requests; skipping rollout warmup")
            return
        sid = self._WARMUP_SID
        free_before = self.kv_cache.manager.block_pool.get_num_free_blocks()
        try:
            for request in self.pipeline.ar_diffusion_warmup_requests(sid):
                self.execute_model(request)
        except Exception as exc:  # noqa: BLE001 - warmup must not make model load fail
            logger.warning("AR-Diffusion rollout warmup failed (%s); using lazy capture", exc)
        finally:
            self._release_session(
                sid,
                reset_model=False,
                reason="warmup_complete",
                suppress_errors=True,
            )
            self._perf_e2e_times.clear()
            free_after = self.kv_cache.manager.block_pool.get_num_free_blocks()
            if free_after != free_before:
                logger.warning(
                    "AR-Diffusion warmup did not restore the KV pool (free %d -> %d)",
                    free_before,
                    free_after,
                )
