# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler grants with real rank-local CPU pools."""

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
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError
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
from vllm_omni.experimental.ar_diffusion.kv_cache.grants import (
    KVExecutionRequest,
    KVGrantScheduler,
    RingDemand,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVPolicy, NoisyKVState
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _wave():
    return DiffusionSchedulerOutput(0, [], CachedRequestData(["session"]), set(), 1, 0)


def _paged_runner():
    cache, state = _paged()
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache
    runner.noisy_kv_cache = None
    runner.kv_cache_manager = cache.cache_manager
    runner._sessions = {"session": state}
    runner._session_capacity = 2
    runner._ar_diffusion_kv_cache_spec = SimpleNamespace(multi_block_rollout=True, segmented=None, prefill_frames=0)
    runner._grant_generation = 0
    return runner


_process_runner = functools.cache(_paged_runner)


def _window_worker(output):
    runner = _process_runner()
    if not output.kv_block_grants:
        return runner.kv_execution_request(output)
    state = runner._sessions["session"]
    pages = []
    grant = output.kv_block_grants[0]
    with runner.bind_kv_grant(grant, 0, tuple(output.scheduled_request_ids)):
        for _ in range(18):
            view = state.get_kv_caches("positive", 4, True)[0].forward_ctx
            view.ensure_video_slots(torch.device("cpu"))
            pages.extend(view.current_video_block_ids)
            runner.kv_cache.blocks.key_pools[0][view.current_video_slot_mapping] = 1
            state.commit_paged_context("positive")
    return runner.kv_execution_result(0, grant.generation), pages


def test_scheduler_window_grant_crosses_process_boundary():
    output = _wave()
    scheduler = KVGrantScheduler(1)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        demand = executor.submit(_window_worker, scheduler.probe(output)).result(timeout=90)
        scheduler.reserve(output, [demand])
        grant = output.kv_block_grants[0]
        # Reverse the physical order so an independent Worker allocator cannot pass.
        output.kv_block_grants = (replace(grant, block_ids=grant.block_ids[::-1]),)
        result, pages = executor.submit(_window_worker, output).result(timeout=90)
    assert pages[0] == grant.block_ids[-1]
    assert set(pages) == set(grant.block_ids)
    assert len(result.resident) == 2
    scheduler.finish([result])
    assert scheduler.pools[0].held == result.resident


def test_grant_failure_rollback_and_stale_replay():
    runner = _paged_runner()
    output = _wave()
    request = runner.kv_execution_request(output)
    scheduler = KVGrantScheduler(2)
    oversized = replace(request, demand=replace(request.demand, frames=100000))
    with pytest.raises(DiffusionKVAdmissionError):
        scheduler.reserve(output, [request, oversized])
    assert not output.kv_block_grants
    assert not any(pool.held for pool in scheduler.pools)
    scheduler.reserve(output, [request, request])
    grant = output.kv_block_grants[0]
    with (
        pytest.raises(RuntimeError, match="exhausted"),
        runner.bind_kv_grant(replace(grant, block_ids=()), 0, grant.request_ids),
    ):
        runner.kv_cache.allocate_chunk(runner._sessions["session"].adapter("positive"))
    failed = runner.kv_execution_result(0, grant.generation)
    assert not failed.successful
    with pytest.raises(RuntimeError, match="Stale"), runner.bind_kv_grant(grant, 0, grant.request_ids):
        pass
    with pytest.raises(RuntimeError, match="Stale"):
        scheduler.finish([failed, failed])
    with pytest.raises(RuntimeError, match="outside"):
        scheduler.finish([failed, replace(failed, rank=1, resident=frozenset({999}))])
    assert not scheduler.finish([failed, replace(failed, rank=1)])
    assert not scheduler.pending
    assert not any(pool.held for pool in scheduler.pools)


def test_noisy_serial_admission_reuses_blocks_within_one_grant():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.noisy_kv_cache = cache = _cache()
    runner._grant_generation = 0
    config = replace(cache.cache_manager.native_manager.kv_cache_config, num_blocks=2)
    plan = build_cell_plan(CellSchedule(1, 1, 1, 1, Ordering.SELF_FORCING, 0, blocks=1, blocks_per_rank=1))
    owners = ("first", "second")
    output = DiffusionSchedulerOutput(0, [], CachedRequestData(list(owners)), set(), 2, 0)
    request = KVExecutionRequest(config, frozenset(), RingDemand(0, (1, 1), max_batch_size=1), owners)
    scheduler = KVGrantScheduler(1)
    scheduler.reserve(output, [request])
    grant = output.kv_block_grants[0]
    assert grant.block_ids == (1,)
    state = NoisyKVState(cache)
    with runner.bind_kv_grant(grant, 0, owners):
        for owner in owners:
            state.begin_request(owner, plan, chunk_tokens=4)
            assert cache.policy(owner).block_ids == grant.block_ids
            with pytest.raises(RuntimeError, match="grant exhausted"):
                state.begin_request("extra", plan, chunk_tokens=4)
            assert "extra" not in cache.cache_manager.sequences
            state.finish_request(owner)
    assert scheduler.finish([runner.kv_execution_result(0, grant.generation)])
    assert not scheduler.pools[0].held


@pytest.mark.parametrize(
    "ordering,replicas", [(Ordering.SELF_FORCING, 1), (Ordering.LATEST_KV, 3), (Ordering.SAME_STEP, 2)]
)
def test_noisy_grants_cover_cell_writes_and_remote_receives(ordering, replicas):
    schedule = CellSchedule(16, 2, replicas, 1, ordering, 3, blocks=2, blocks_per_rank=2)
    plan = build_cell_plan(schedule)
    scheduler = KVGrantScheduler(replicas)
    output = _wave()
    caches = [_cache(max_chunk_tokens=8) for _ in range(replicas)]
    requests = [
        KVExecutionRequest(
            cache.cache_manager.native_manager.kv_cache_config,
            frozenset(),
            RingDemand(0, (NoisyKVPolicy.required_blocks(schedule),), 1),
        )
        for cache in caches
    ]
    scheduler.reserve(output, requests)
    reports = []
    for rank, cache in enumerate(caches):
        runner = object.__new__(ARDiffusionModelRunner)
        runner.noisy_kv_cache = cache
        runner._grant_generation = 0
        state = NoisyKVState(cache)
        state.bind_rank(rank, None)
        grant = output.kv_block_grants[rank]
        grant = replace(grant, block_ids=grant.block_ids[::-1])
        with runner.bind_kv_grant(grant, rank, ("session",)):
            state.begin_request("session", plan, chunk_tokens=8)
            policy = cache.policy("session")
            assert policy.block_ids == grant.block_ids
            for tick in range(PRIOR_HANDOFF_SLOT, plan.num_slots):
                task = plan.task(tick, rank)
                if task is not None:
                    tasks = (("session", task),)
                    view = state.prepare(tasks)[0][0]
                    assert view.video_slots[0].item() == policy.block_id(task) * 8
                    state.publish(tasks)
                for transfer in plan.transfers(tick):
                    if transfer.dst == rank:
                        key, _ = cache.chunk_views("session", transfer.version)
                        block = policy.block_id(transfer.version)
                        assert block in grant.block_ids
                        assert key.data_ptr() == cache.blocks.key_pools[transfer.version[2]][block * 8].data_ptr()
            state.finish_request("session")
        reports.append(runner.kv_execution_result(rank, grant.generation))
        assert cache.cache_manager.native_manager.coordinator.single_type_managers[0].granted_blocks is None
        assert not cache.cache_manager.sequences
    scheduler.finish(reports)
    assert all(not pool.held for pool in scheduler.pools)


def test_segment_grants_reuse_only_retired_pages():
    runner = _paged_runner()
    runner.kv_cache = cache = make_cache()
    runner.kv_cache_manager = cache.cache_manager
    runner._sessions = {"session": make_state(cache)}
    runner._ar_diffusion_kv_cache_spec.segmented = SPEC
    segments = runner._sessions["session"].segmented("main")
    scheduler = KVGrantScheduler(1)
    for turn in range(2):
        output = _wave()
        scheduler.reserve(output, [runner.kv_execution_request(output)])
        grant = output.kv_block_grants[0]
        assert len(grant.block_ids) == SPEC.retained_blocks(16) + SPEC.pending_blocks(16)
        with runner.bind_kv_grant(grant, 0, grant.request_ids):
            for step in range(12):
                previous = set(segments.resident_block_ids())
                append(segments, (17, 3), offset=turn * 12 + step)
                assert previous.isdisjoint(segments.resident_block_ids())
                assert set(segments.resident_block_ids()).issubset(grant.block_ids)
        assert scheduler.finish([runner.kv_execution_result(0, grant.generation)])
        assert scheduler.pools[0].held == set(segments.resident_block_ids())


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
def test_engine_grants_reach_worker_and_recover_after_failure(step, explicit):
    runner = _paged_runner()
    runner._ar_diffusion_kv_cache_spec.multi_block_rollout = False
    engine = _engine(runner, step=step, explicit=explicit)
    scheduler = engine.scheduler.kv_grants
    state = runner._sessions["session"]
    window = runner.kv_cache.manager.coordinator.single_type_managers[0]

    def run(*args, **kwargs):
        if scheduler.generation == 1:
            raise ValueError("model rejected this input")
        ctx = state.get_kv_caches("positive", 4, True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        assert ctx.current_video_block_ids == [scheduler.pending[0].block_ids[0]]
        state.commit_paged_context("positive")
        if step:
            return BatchRunnerOutput.from_list([RunnerOutput("session", 1, False, None)])
        return DiffusionOutput()

    runner.execute_model = runner.execute_stepwise = run
    if step:
        with pytest.raises(ValueError, match="model rejected"):
            engine.execute_fn(_wave())
    else:
        result = engine.execute_fn(_new_output("session", session_id="session"))
        assert "model rejected" in result["session"].result.error
    assert window.granted_blocks is None
    assert not scheduler.pending and not scheduler.pools[0].held
    output = _new_output("session", session_id="session")
    engine.execute_fn(output)
    assert len(output.kv_block_grants[0].block_ids) == 2  # one frame per local CFG branch
    assert window.granted_blocks is None
    assert scheduler.pools[0].held == set(state.resident_block_ids())
    engine.scheduler.close()
    assert not scheduler.pools


def test_completion_rpc_retry_fences_the_previous_grant(monkeypatch):
    runner = _paged_runner()
    engine = _engine(runner, step=False, explicit=True)
    runner.execute_model = lambda *args, **kwargs: DiffusionOutput()
    scheduler = engine.scheduler.kv_grants
    rpc = engine.executor.collective_rpc
    calls = []

    def drop_one_reply(method, **kwargs):
        result = rpc(method, **kwargs)
        calls.append(method)
        if method == "get_kv_execution_results" and len(calls) == 3:
            raise TimeoutError("completion reply lost")
        return result

    monkeypatch.setattr(engine.executor, "collective_rpc", drop_one_reply)
    with pytest.raises(TimeoutError):
        engine.execute_fn(_new_output("session"))
    assert scheduler.pending and scheduler.pools[0].held
    engine.execute_fn(_new_output("session"))
    assert calls[3:5] == ["get_kv_execution_results", "get_kv_execution_requests"]
    assert not scheduler.pending and not scheduler.pools[0].held


def test_noisy_batch_grants_follow_pipeline_schedules_and_retained_history():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.noisy_kv_cache = cache = _cache(max_batch_size=2)
    runner.kv_cache_manager = cache.cache_manager
    runner.pipeline = _bare_pipeline(history=2)
    runner.pipeline.transformer = SimpleNamespace(num_layers=2, local_num_layers=2)
    runner._grant_generation = 0
    engine = _engine(runner, step=False, explicit=True)
    scheduler = engine.scheduler.kv_grants

    def run_batch(output, config):
        views = NoisyKVState(cache)
        views.bind_rank(0, None)
        active = []
        for item in output.scheduled_new_reqs:
            binding, schedule = runner.pipeline.ar_diffusion_kv_schedule(item.req)
            plan = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
            views.begin_request(binding.owner, plan, chunk_tokens=4, persist=True)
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
            item.req.sampling_params.extra_args = dict(item.req.sampling_params.extra_args, session_id=item.request_id)
        assert "ignored_tensor" not in scheduler.probe(output).scheduled_new_reqs[0].req.sampling_params.extra_args
        engine.execute_fn(output)
        assert len(output.kv_block_grants[0].block_ids) == (6 if base == 0 else 0)
        assert len(scheduler.pools[0].held) == 6
        assert scheduler.pools[0].held == runner._kv_residency()
        assert cache.cache_manager.native_manager.coordinator.single_type_managers[0].granted_blocks is None
