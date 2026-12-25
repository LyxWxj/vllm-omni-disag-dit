# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler reservations with real rank-local CPU pools."""

from __future__ import annotations

import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.ar_diffusion.test_kv_backend import _paged
from tests.diffusion.ar_diffusion.test_noisy_kv import _cache
from tests.diffusion.ar_diffusion.test_segmented_kv import SPEC, append, make_cache, make_state
from tests.diffusion.models.causvid_wan.test_causvid_wan_layers import _bare_pipeline
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.model_runner_backend import DiffusionKVModelRunnerBackend
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    PRIOR_HANDOFF_SLOT,
    CellSchedule,
    Ordering,
    build_cell_plan,
    expected_prior_cells,
)
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerWrapperBase
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS, ARDiffusionEngine
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVPolicy, NoisyKVState
from vllm_omni.experimental.ar_diffusion.kv_cache.reservation import KVExecutionRequest, KVReservationTarget
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _wave():
    return DiffusionSchedulerOutput(0, [], CachedRequestData(["session"]), set(), 1, 0)


def _paged_runner():
    cache, state = _paged()
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache
    runner._sessions = {"session": state}
    runner.od_config = SimpleNamespace(step_execution=True)
    runner._session_capacity = 2
    runner._ar_diffusion_kv_cache_spec = SimpleNamespace(multi_block_rollout=True, segmented=None, prefill_frames=0)
    return runner


_process_runner = functools.cache(_paged_runner)


def _window_worker(output):
    runner = _process_runner()
    if not output.kv_metadata_by_rank:
        return runner.kv_execution_request(output)
    state = runner._sessions["session"]
    pages = []
    with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], ()):
        for _ in range(18):
            view = state.get_kv_caches("positive", 4, True)[0].forward_ctx
            view.ensure_video_slots(torch.device("cpu"))
            pages.extend(view.current_video_block_ids)
            runner.kv_cache.blocks.key_pools[0][view.current_video_slot_mapping] = 1
            state.commit_paged_context("positive")
    return state.resident_block_ids(), pages


def _pages(output, request_id="session", rank=0):
    return output.kv_metadata_by_rank[rank][request_id].sequences[0].block_ids[0]


def _assert_released(scheduler):
    for manager in scheduler._execution_kv_managers:
        assert isinstance(manager, DiffusionKVCacheManager)
        assert not manager.sequences
        assert (
            manager.native_manager.block_pool.get_num_free_blocks()
            == manager.native_manager.kv_cache_config.num_blocks - 1
        )


def test_scheduler_window_reservation_crosses_process_boundary():
    output = _wave()
    scheduler = StepScheduler()
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        demand = executor.submit(_window_worker, KVExecutionRequest.probe(output)).result(timeout=90)
        with scheduler.reserve_execution_kv(output, [demand]):
            # Reverse the physical order so an independent Worker allocator cannot pass.
            assigned = _pages(output)
            assigned.reverse()
            resident, pages = executor.submit(_window_worker, output).result(timeout=90)
            assert pages[0] == assigned[0]
            assert set(pages) == set(assigned)
            assert len(resident) == 2
    _assert_released(scheduler)


def test_reservation_rollback_and_invalid_metadata():
    runner = _paged_runner()
    output = _wave()
    request = runner.kv_execution_request(output)
    scheduler = StepScheduler()
    oversized = replace(request, targets=(KVReservationTarget("session", 100000),))
    with pytest.raises(DiffusionKVAdmissionError), scheduler.reserve_execution_kv(output, [request, oversized]):
        pytest.fail("oversized second rank was admitted")
    assert not output.kv_metadata_by_rank
    _assert_released(scheduler)
    with scheduler.reserve_execution_kv(output, [request, request]):
        metadata = output.kv_metadata_by_rank[0]
        ids = _pages(output)
        for invalid in ([0], [1, 1], [-1], [request.config.num_blocks]):
            ids[:] = invalid
            with pytest.raises(ValueError, match="page IDs"), runner.bind_diffusion_kv_metadata(metadata, ()):
                pass
        ids.clear()
        with pytest.raises(ValueError, match="table length"), runner.bind_diffusion_kv_metadata(metadata, ()):
            pass
        metadata["session"].sequences[0].seq_len = 0
        with pytest.raises(RuntimeError, match="exhausted"), runner.bind_diffusion_kv_metadata(metadata, ()):
            runner.kv_cache.allocate_chunk(runner._sessions["session"].adapter("positive"))
    _assert_released(scheduler)


def test_noisy_serial_admission_reuses_only_retired_blocks():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache = _cache()
    config = replace(cache.manager.kv_cache_config, num_blocks=2)
    plan = build_cell_plan(CellSchedule(1, 1, 1, 1, Ordering.SELF_FORCING, 0, blocks=1, blocks_per_rank=1))
    owners = ("first", "second")
    output = _new_output(*owners)
    targets = tuple(KVReservationTarget(owner, 1, temporary=True) for owner in owners)
    scheduler = RequestScheduler()
    state = NoisyKVState(cache)
    with scheduler.reserve_execution_kv(output, [KVExecutionRequest(config, frozenset(), targets)]):
        with runner.bind_diffusion_kv_metadata(
            output.kv_metadata_by_rank[0], [item.req for item in output.scheduled_new_reqs]
        ):
            for owner in owners:
                state.begin_request(owner, plan, chunk_tokens=4)
                assert cache.noisy.policy(owner).block_ids == (1,)
                with pytest.raises(RuntimeError, match="Missing Scheduler"):
                    state.begin_request("extra", plan, chunk_tokens=4)
                assert "extra" not in cache.cache_manager.sequences
                state.finish_request(owner)
    _assert_released(scheduler)


@pytest.mark.parametrize(
    "ordering,replicas", [(Ordering.SELF_FORCING, 1), (Ordering.LATEST_KV, 3), (Ordering.SAME_STEP, 2)]
)
def test_noisy_reservations_cover_cell_writes_and_remote_receives(ordering, replicas):
    schedule = CellSchedule(16, 2, replicas, 1, ordering, 3, blocks=2, blocks_per_rank=2)
    plan = build_cell_plan(schedule)
    scheduler = RequestScheduler()
    output = _new_output("session")
    caches = [_cache(max_chunk_tokens=8) for _ in range(replicas)]
    target = KVReservationTarget("session", NoisyKVPolicy.required_blocks(schedule))
    requests = [KVExecutionRequest(cache.manager.kv_cache_config, frozenset(), (target,)) for cache in caches]
    with scheduler.reserve_execution_kv(output, requests):
        for rank, cache in enumerate(caches):
            runner = object.__new__(ARDiffusionModelRunner)
            runner.kv_cache = cache
            state = NoisyKVState(cache)
            state.bind_rank(rank, None)
            assigned = _pages(output, rank=rank)
            assigned.reverse()
            with runner.bind_diffusion_kv_metadata(
                output.kv_metadata_by_rank[rank], [output.scheduled_new_reqs[0].req]
            ):
                state.begin_request("session", plan, chunk_tokens=8)
                policy = cache.noisy.policy("session")
                assert policy.block_ids == tuple(assigned)
                for tick in range(PRIOR_HANDOFF_SLOT, plan.num_slots):
                    task = plan.task(tick, rank)
                    if task is not None:
                        tasks = (("session", task),)
                        view = state.prepare(tasks)[0][0]
                        assert view.video_slots[0].item() == policy.block_id(task) * 8
                        state.publish(tasks)
                    for transfer in plan.transfers(tick):
                        if transfer.dst == rank:
                            key, _ = cache.noisy.chunk_views("session", transfer.version)
                            block = policy.block_id(transfer.version)
                            assert block in tuple(assigned)
                            assert key.data_ptr() == cache.blocks.key_pools[transfer.version[2]][block * 8].data_ptr()
                state.finish_request("session")
            assert cache.manager.coordinator.single_type_managers[0].reserved_blocks is None
            assert not cache.cache_manager.sequences
    _assert_released(scheduler)


def test_segment_reservations_reuse_only_retired_pages():
    runner = _paged_runner()
    runner.kv_cache = cache = make_cache()
    runner._sessions = {"session": make_state(cache)}
    runner._ar_diffusion_kv_cache_spec.segmented = SPEC
    segments = runner._sessions["session"].segmented("main")
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None)])
    allocation = scheduler.streaming_kv
    pool = allocation.pools[0]
    for turn in range(2):
        output = _wave()
        allocation.schedule(output)
        assigned = _pages(output)
        assert len(assigned) == SPEC.retained_blocks(16) + SPEC.pending_blocks(16)
        with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], ()):
            for step in range(12):
                previous = set(segments.resident_block_ids())
                append(segments, (17, 3), offset=turn * 12 + step)
                assert previous.isdisjoint(segments.resident_block_ids())
                assert set(segments.resident_block_ids()).issubset(assigned)
        commits = runner.kv_commits(output.kv_metadata.for_rank(0))
        allocation.update(output, RunnerOutput("session", kv_commits=(commits,)))
        assert pool.history["session"] == tuple(segments.resident_block_ids())
        assert not pool.pending
    previous = pool.history["session"]
    pool.trim("session", previous[:1])
    assert pool.history["session"] == previous[:1]
    assert pool.manager.native_manager.block_pool.get_num_free_blocks() == pool.spec.config.num_blocks - 2
    scheduler.close()


def _engine(runner, *, step, explicit):
    cls = DiffusionEngine if explicit else ARDiffusionEngine
    engine = object.__new__(cls)
    engine.od_config = runner.od_config = SimpleNamespace(
        diffusion_model_runner_cls=AR_DIFFUSION_MODEL_RUNNER_CLS if explicit else None,
        num_gpus=1,
        step_execution=step,
    )
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH if step else DiffusionExecutionMode.REQUEST_BATCH
    engine.scheduler = StepScheduler() if step else RequestScheduler()
    engine.executor = executor = object.__new__(UniProcDiffusionExecutor)
    executor.od_config = engine.od_config
    executor._closed = False
    executor.driver_worker = wrapper = object.__new__(WorkerWrapperBase)
    wrapper.worker = worker = object.__new__(DiffusionWorker)
    worker.od_config = engine.od_config
    worker.model_runner = runner
    worker.lora_manager = None
    worker.rank = 0
    worker._step_lora_state = {}
    worker._flashinfer_autotune_context = lambda *args, **kwargs: nullcontext()
    worker._finish_flashinfer_tuning = lambda *args, **kwargs: None
    engine._init_execute_fn()
    return engine


def _new_output(*ids, **extra):
    requests = []
    for rid in ids:
        params = OmniDiffusionSamplingParams(extra_args=extra, num_inference_steps=2)
        request = OmniDiffusionRequest(prompt="a", request_id=rid, sampling_params=params)
        requests.append(NewRequestData(rid, request))
    return DiffusionSchedulerOutput(0, requests, CachedRequestData.make_empty(), set(), len(ids), 0)


@pytest.mark.parametrize("step,explicit", [(False, True), (True, False)])
def test_engine_reservations_reach_worker_and_recover_after_failure(step, explicit):
    runner = _paged_runner()
    runner._ar_diffusion_kv_cache_spec.multi_block_rollout = False
    engine = _engine(runner, step=step, explicit=explicit)
    scheduler = engine.scheduler
    state = runner._sessions["session"]
    window = runner.kv_cache.manager.coordinator.single_type_managers[0]

    first = True

    def run(*args, **kwargs):
        nonlocal first
        if first:
            first = False
            raise ValueError("model rejected this input")
        ctx = state.get_kv_caches("positive", 4, True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        assert ctx.current_video_block_ids == _pages(output)[:1]
        state.commit_paged_context("positive")
        if step:
            return BatchRunnerOutput.from_list([RunnerOutput("session", 1, False, None)])
        return DiffusionOutput()

    runner.execute_model = runner.execute_stepwise = run
    runner.close_session = lambda owner: None
    runner.release_step_requests = lambda ids: None
    output = _wave() if step else _new_output("session", session_id="session")
    allocation = scheduler.streaming_kv
    allocation.schedule(output)
    result = engine.execute_fn(output)
    assert "model rejected" in result["session"].result.error
    allocation.update(output, result)
    assert window.reserved_blocks is None
    assert not allocation.pools[0].pending
    output = _new_output("session", session_id="session")
    allocation.schedule(output)
    result = engine.execute_fn(output)
    allocation.update(output, result)
    assert result["session"].result is None or not result["session"].result.error
    assert len(_pages(output)) == 2  # one frame per local CFG branch
    worker = engine.executor.driver_worker.worker
    with pytest.raises(ValueError, match="Stale"), worker._bind_scheduled_kv(output):
        pass
    with pytest.raises(RuntimeError, match="Missing Scheduler"), worker._bind_scheduled_kv(_wave()):
        pass
    assert window.reserved_blocks is None
    _assert_released(scheduler)
    engine.scheduler.close()
    assert not scheduler._execution_kv_managers


def test_noisy_batch_reservations_follow_session_even_in_reverse_order():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache = _cache(max_batch_size=2)
    runner.pipeline = _bare_pipeline(history=2)
    runner.pipeline.transformer = SimpleNamespace(num_layers=2, local_num_layers=2)
    engine = _engine(runner, step=False, explicit=True)
    scheduler = engine.scheduler

    def run_batch(output, config):
        views = NoisyKVState(cache)
        views.bind_rank(0, None)
        active = []
        for item in reversed(output.scheduled_new_reqs):
            binding, schedule = runner.pipeline.ar_diffusion_kv_schedule(item.req)
            plan = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
            views.begin_request(binding.owner, plan, chunk_tokens=4, persist=True)
            assert cache.noisy.policy(binding.owner).block_ids == tuple(_pages(output, item.request_id))
            active.append((binding.owner, plan))
        for tick in range(max(plan.num_slots for _, plan in active)):
            tasks = tuple((owner, cell) for owner, plan in active if (cell := plan.task(tick, 0)) is not None)
            if tasks:
                views.prepare(tasks)
                views.publish(tasks)
            for owner, plan in active:
                if tick + 1 == plan.num_slots:
                    views.finish_request(owner)
        return BatchRunnerOutput.from_list(
            [RunnerOutput(rid, None, True, DiffusionOutput()) for rid in output.scheduled_request_ids]
        )

    runner.execute_model_batch = run_batch
    for base in (0, 4):
        output = _new_output("a", "b", num_chunks=4, chunk_base=base, ignored_tensor=torch.ones(5))
        for item in output.scheduled_new_reqs:
            item.req.sampling_params.extra_args = dict(
                item.req.sampling_params.extra_args, session_id="world-" + item.request_id
            )
        allocation = scheduler.streaming_kv
        allocation.schedule(output)
        result = engine.execute_fn(output)
        allocation.update(output, result)
        assert allocation.pools[0].history["world-a"] == tuple(_pages(output, "a"))
        if base == 0:
            initial = tuple(_pages(output, "a"))
        else:
            assert tuple(_pages(output, "a")) == initial
        assert set(_pages(output, "a")).isdisjoint(_pages(output, "b"))
        assert len(_pages(output, "a")) == len(_pages(output, "b")) == 3
        if base == 0:
            continuation = _new_output("next", session_id="world-a", chunk_base=4, num_chunks=4)
            allocation.schedule(continuation)
            try:
                _pages(continuation, "next").reverse()
                with (
                    pytest.raises(ValueError, match="continuation"),
                    runner.bind_diffusion_kv_metadata(
                        continuation.kv_metadata_by_rank[0], [continuation.scheduled_new_reqs[0].req]
                    ),
                ):
                    pass
            finally:
                allocation.pools[0].rollback()
        assert cache.manager.coordinator.single_type_managers[0].reserved_blocks is None
        _assert_released(scheduler)
    assert len(allocation.pools[0].history) == 2
    runner.release_noisy_kv("world-a")
    engine._retire_streaming_history("close_ar_diffusion_session", ("world-a",), {})
    assert list(allocation.pools[0].history) == ["world-b"]
    scheduler.close()


def test_ar_and_noisy_tensors_are_owned_by_diffusion_kv_backend():
    backend = DiffusionKVModelRunnerBackend(
        vllm_config=SimpleNamespace(),
        od_config=SimpleNamespace(),
        device=torch.device("cpu"),
    )
    cache, _ = _paged()
    ar_cache = type(cache)(
        cache.config,
        num_layers=1,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float32,
        block_size=4,
        max_model_len=64,
        available_bytes=8192,
        kv_branches=cache.kv_branches,
        session_capacity=2,
        device=torch.device("cpu"),
        kv_backend=backend,
    )
    assert ar_cache.blocks is backend.block_cache
    ar_cache.close()
    assert backend.block_cache is None

    noisy = _cache(num_planes=2)
    noisy_cache = type(noisy).for_noisy(
        noisy.noisy_spec,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_batch_size=1,
        kv_backend=backend,
    )
    assert noisy_cache.blocks is backend.block_cache
    assert noisy_cache.noisy is not None
    assert backend.layer_storage(0, plane=1) is noisy_cache.blocks.layer_storage(0, 1)
    ar_cache.close()
    assert noisy_cache.blocks is backend.block_cache
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = ar_cache.blocks
    noisy_cache.close()


def test_bounded_session_history_survives_interleaving_eviction_and_reset():
    from tests.diffusion.ar_diffusion.test_capability_runner import (
        CapablePipeline,
        commit_one_block,
        lingbot_like_spec,
        make_runner,
    )

    runner = make_runner(CapablePipeline(lingbot_like_spec(capacity=2)))
    scheduler = RequestScheduler()
    spec = runner.streaming_kv_config(None)
    scheduler.initialize_streaming_kv([replace(spec, config=replace(spec.config, num_blocks=16))])
    pool = scheduler.streaming_kv.pools[0]
    # Six live frames per owner, three in flight and the native null block.
    for tick, owner in enumerate(("default", "b", "default", "b", "default", "c", "c")):
        reset = tick == 6
        args = {} if owner == "default" else {"session_id": owner}
        output = _new_output(str(tick), reset=reset, **args)
        prior = {key: set(state.resident_block_ids()) for key, state in runner._sessions.items()}
        resident = set().union(*prior.values())
        scheduler.streaming_kv.schedule(output)
        assigned = _pages(output, str(tick))
        if tick == 4:
            assert len(resident) == 12
            assert resident.isdisjoint(assigned)
        if tick == 5:
            assert set(assigned) <= prior["b"]
        with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], [output.scheduled_new_reqs[0].req]):
            if reset:
                runner.reset_session(owner)
            state = commit_one_block(runner, owner, "main")
            assert set(state.resident_block_ids()) <= set(assigned) | prior.get(owner, set())
            for other, current in runner._sessions.items():
                if other != owner:
                    assert set(current.resident_block_ids()) == prior[other]
                    assert prior[other].isdisjoint(state.resident_block_ids())
        commits = runner.kv_commits(output.kv_metadata.for_rank(0))
        scheduler.streaming_kv.update(output, RunnerOutput(str(tick), kv_commits=(commits,)))
        assert list(pool.history) == list(runner._sessions)
        assert pool.history[owner] == tuple(state.resident_block_ids())
    assert list(runner._sessions) == ["default", "c"]
    runner.close_session("c")
    scheduler.streaming_kv.release("c")
    assert set(pool.history) == {"default"}
    scheduler.close()
    _assert_released(scheduler)


@pytest.mark.parametrize("same_request", [True, False])
def test_partial_rank_failure_discards_only_matching_execution(monkeypatch, same_request):
    runner = _paged_runner()
    engine = _engine(runner, step=False, explicit=True)
    worker = engine.executor.driver_worker.worker
    output = _new_output("req", session_id="session")
    rank = runner.kv_execution_request(output)
    peer = rank if same_request else replace(rank, targets=(KVReservationTarget("other-dp", 1),))
    closed = []
    runner.close_session = closed.append
    monkeypatch.setattr(
        "vllm_omni.diffusion.worker.diffusion_worker._all_gather_rank_values", lambda ok: [ok, (False, {})]
    )
    expected = pytest.raises(RuntimeError, match="another Worker rank") if same_request else nullcontext()
    with engine.scheduler.reserve_execution_kv(output, [rank, peer]), expected, worker._bind_scheduled_kv(output):
        assert runner.kv_cache.manager.coordinator.single_type_managers[0].reserved_blocks
    assert closed == (["session"] if same_request else [])
    assert runner.kv_cache.manager.coordinator.single_type_managers[0].reserved_blocks is None
    _assert_released(engine.scheduler)


def test_dispatch_selects_shared_or_rank_local_metadata():
    from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata

    output = _new_output("a")
    shared = DiffusionKVMetadata("a", 1, ())
    output.scheduled_new_reqs[0].diffusion_kv_metadata = shared
    assert output.kv_metadata.for_rank(7) == {"a": shared}
    output.kv_metadata_by_rank = ({}, {"a": shared})
    with pytest.raises(ValueError, match="Ambiguous"):
        output.kv_metadata.for_rank(1)
    output.scheduled_new_reqs.clear()
    assert output.kv_metadata.for_rank(0) == {}
    assert output.kv_metadata.for_rank(1)["a"] is shared
    with pytest.raises(ValueError, match="Missing"):
        output.kv_metadata.for_rank(2)


def test_noisy_scheduler_retains_only_confirmed_rings_and_rejects_overcommit():
    from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVCommit
    from vllm_omni.diffusion.sched.interface import SchedulerRequestState

    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = _cache(max_batch_size=1)
    runner.pipeline = _bare_pipeline(history=2)
    scheduler = RequestScheduler()
    spec = runner.streaming_kv_config(None)
    scheduler.initialize_streaming_kv([replace(spec, config=replace(spec.config, num_blocks=4))])
    pool = scheduler.streaming_kv.pools[0]
    initial = ()
    for rid, owner in (("one", "a"), ("two", "b"), ("three", "a")):
        req = _new_output(rid, session_id=owner, num_chunks=4).scheduled_new_reqs[0].req
        scheduler._request_states[rid] = SchedulerRequestState(request_id=rid, req=req, sampling_params_key=None)
        scheduler._waiting.append(rid)
        out = scheduler.schedule()
        if owner == "b":
            assert out.is_empty
            assert rid in out.finished_req_ids
            assert pool.history["a"] == initial
            continue
        item = out.kv_metadata.for_rank(0)[rid]
        table = tuple(_pages(out, rid))
        if rid == "one":
            initial = table
        else:
            assert table == initial
        commit = DiffusionKVCommit(rid, item.allocation_generation, owner, table)
        result = RunnerOutput(rid, finished=True, async_output_id="done", kv_commits=({rid: commit},))
        scheduler.update_from_output(out, result)
        assert pool.history[owner] == table
        assert pool.manager.native_manager.block_pool.get_num_free_blocks() == 0
    scheduler.streaming_kv.release("a")
    assert pool.manager.native_manager.block_pool.get_num_free_blocks() == 3


def test_cached_dispatch_refuses_stale_commit_and_retains_cancelled_pages_until_confirmation():
    runner = _paged_runner()
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None)])
    allocation = scheduler.streaming_kv
    pool = allocation.pools[0]
    wave = _wave()
    allocation.schedule(wave)
    with runner.bind_diffusion_kv_metadata(wave.kv_metadata.for_rank(0), ()):
        state = runner._sessions["session"]
        state.get_kv_caches("positive", 4, True)
        state.commit_paged_context("positive")
    previous = RunnerOutput("session", kv_commits=(runner.kv_commits(wave.kv_metadata.for_rank(0)),))
    allocation.update(wave, previous)
    next_wave = _wave()
    allocation.schedule(next_wave)
    with pytest.raises(RuntimeError, match="Invalid streaming KV commit"):
        allocation.update(wave, previous)
    assert pool.history["session"] == tuple(state.resident_block_ids())
    allocation.cancel("session")
    assert pool.pending
    current = runner.kv_commits(next_wave.kv_metadata.for_rank(0))
    allocation.update(next_wave, RunnerOutput("session", kv_commits=(current,)))
    assert not pool.history
    assert pool.manager.native_manager.block_pool.get_num_free_blocks() == pool.spec.config.num_blocks - 1
