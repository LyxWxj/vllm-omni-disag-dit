# AR-Diffusion KV backends and compute members

The AR runner uses the existing Request and Stepwise entry points. The
Scheduler grants blocks for one invocation. Noisy PP executes its Cell plan
inside the Pipeline's Request forward.

## Backend boundary

`KVBackend[TaskT, ViewT]` defines `prepare(tasks)` and `publish(tasks)`.
Preparation lends one ordered read/write view to each logical computation;
publication confirms successful model writes. Models choose which products
become history. Publication does not mean device or transfer completion.

| Backend | Logical unit | Task | Model-facing view |
| --- | --- | --- | --- |
| Legacy chunk/window | One chunk's computation | `PagedKVTask(branch, seq_len, commit_current)` | Paged layer contexts, lowering to `ARDiffusionPagedLayerInputs` |
| Noisy ring | One Cell/block computation | Owner and cell coordinates | Noisy layer contexts over the shared block table |

`ARDiffusionKVState` and `NoisyKVState` implement the backend contract.
Existing legacy `get_kv_caches` and `commit_paged_context` enter through
`prepare` and `publish`; the Cell executor uses the same operations. Tasks
retain their backend-specific coordinates: a Cell is not made into a token
range, and a legacy chunk is not forced to produce a Cell at every step.
The existing exact-token segmented interface remains separate; it is not
silently converted into a paged attention view.

The Worker-local layer storage representation is shared with the diffusion
request cache. Each layer exposes K and V pages as
`[blocks, tokens_per_block, heads, head_dim]` views. Flat token-slot views are
available when their strides permit a zero-copy reshape. Native diffusion
caches retain their backend-selected tensor layout and expose strided K/V
views over the same allocation. Chunk-window and NoisyKV lifecycle policies
select logical block IDs from the same native block table.
`DiffusionKVBlockStorage.slot_views` supplies the flat views for AR and NoisyKV
writers. Native views use the backend's resolved layout.

Primary pools use the shared layer-storage representation and are allocated at
model initialization. Runtime allocation and release transfer ownership of
pages or slots inside those pools; they do not create and destroy the backing
GPU tensors on every logical operation.
Backend-specific staging growth and model-private conditioning remain explicit.

## Shared cache manager

`DiffusionKVCacheManager` owns sequence registration, retained-history
registration, active-invocation ownership, LRU selection and release. Its
constructor always receives a `KVCacheConfig` and creates the native
`KVCacheManager`. Its allocation policy binds to that native manager and
implements owner validation, allocation, block-table lookup, release and layer
lookup as member functions. The shared manager calls those policy members.
Each policy stays bound to one native manager for its lifetime.
MoT and AR sequences share one ID registry. The experimental AR runner reaches
the manager through its single `kv_cache.cache_manager` owner.

| Path | Allocation through the manager | History policy and attention view |
| --- | --- | --- |
| MoT prompt and CFG rows | `reserve_request` atomically reserves native vLLM sequence blocks | `publish_request` publishes stable prefixes and `DiffusionKVMetadata` describes worker rows |
| AR frame window and sink | `NativeSequenceKVPolicy` binds the native sequence allocator to the shared manager | `ChunkWindowManager` selects retained frames and compacts storage coordinates |
| AR immutable segments | `NativeSequenceKVPolicy` binds the native sequence allocator to the shared manager | `ARDiffusionSegmentedKVState` publishes complete segments and selects retained handles |
| NoisyKV ring | Native sequence policy allocates one fixed block table per session | Noisy policy maps cells to sink, ring, and Plane coordinates |

All paths allocate from the native vLLM block pool. NoisyKV gives each
session one table containing the recent chunk ring and an optional clean sink.
The table is shared by every local layer and Plane. Plane storage is physically
separate, while logical block IDs and lifetime are shared. Attention expands a
chunk block into the smaller pages required by its kernel. NoisyKV overwrites a
ring entry only when the schedule has moved beyond that entry and transport has
retired.

`get_or_create_history` registers and orders retained owners. The AR runner's
`_sessions` view and Noisy state use the manager's existing registries.
`finish_request(owner)` preserves policy-selected history, and
`release_history(owner)` releases the owner's storage. A failed transport wait
keeps its history entry and slots available for a cleanup retry. Closing the
manager retires registered histories, sequences and slots.
Runner unload closes the shared manager before dropping KV pool references.
A transport-wait failure retains those references so cleanup can be retried.

Explicit AR paged preparation reserves the complete `seq_len` span and stores
its block table in the forward context. Model-facing CFG calls can prepare
both branches before dispatch, so they bind pages when a rank materializes
its attention view. NoisyKV preparation allocates each Cell write through
the shared manager and passes its block IDs to attention. These operations
consume the enclosing `DiffusionKVBlockGrant`. The CausVid pipeline reads the
fixed chunk-token capacity through `SupportsNoisyPPKV.max_chunk_tokens`.

`ARDiffusionKVCache` is the Worker-side owner for both AR paged and NoisyKV
layouts. It owns one `DiffusionKVCacheManager` and one `DiffusionKVBlockCache`
allocation. The NoisyKV mode composes a `NoisyKVAdapter` policy/transport
adapter over those shared primitives. AR mode supplies model geometry, memory
sizing, scratch and staging buffers, cross-attention storage and paged views.
Noisy mode supplies Plane geometry and Cell-to-ring mapping. Model-facing
`prepare` and `publish` operations and typed task coordinates stay with their
execution states. The common lifecycle protocols live in
`diffusion/diffusion_kv/lifecycle.py`, with the experimental import path retained
for existing consumers.

## Scheduler block grants

The engine installs the AR runner's `KVGrantScheduler` on the Scheduler for
both explicit runner selection and the AR engine default. Each rank has a
Scheduler-side `DiffusionKVCacheManager` for ownership and a Worker-side
manager for the corresponding device pool and local attention tables.
One execution can contain many denoising forwards or Cell ticks.

1. A demand RPC sends request IDs, step mode, schedule arguments and tick
   metadata. Each rank reports its pool configuration, resident IDs and the
   model's write geometry or Cell schedules. This also accounts for session
   close, reset and undo since the previous execution.
2. The Scheduler reserves capacity on all ranks before dispatch. A failed
   reservation restores every rank's prior ownership. The executor carries
   one `DiffusionKVBlockGrant` per rank in `DiffusionSchedulerOutput` or
   alongside the single-request RPC.
3. Each Worker checks rank, request IDs and generation. Window and segment
   writers consume ordered page IDs. A page may be reused within the
   invocation only after its reference count reaches zero. NoisyKV writers
   and transfer receivers bind the exact layer-local block for each Cell.
   Missing or exhausted grants fail the execution.
4. A completion RPC collects generation, execution status and resident IDs.
   The Scheduler releases unused capacity after validating all reports.
   A lost reply is retried before the next reservation. A partial rank
   failure closes the affected sessions across ranks.

For a single AR block the Scheduler rounds the committed token span up to
pages per local branch, including any initial prefill. Longer rollouts
reserve the visible sink and recent window plus one in-flight span.
Segmented models use the declared retained and pending bounds. These are
peak reservations. Existing pages of the selected session or its LRU victim
count toward that peak. Scratch and cross-attention buffers stay Worker-local.

For NoisyKV the Scheduler computes each request table size and reserves block IDs before dispatch. Concurrent batch members receive disjoint tables. The Worker maps Cells to ring blocks and Planes, publishes writes, completes transfers, and keeps persistent tables for continuation. The two control RPCs exchange grants and completion metadata. KV tensors stay in rank-local Plane storage or travel through the existing pipeline transport.

## History lifecycle

`KVCacheLifecycle[OwnerT]` distinguishes request computation completion from
history lifetime:

- `finish_request(owner)` retires temporary invocation state, retaining the
  model's selected history.
- `release_history(owner)` returns retained storage after computation has
  retired. Session reset/close, ring reuse and fail-closed cleanup use this
  boundary. Legacy owners may be branch adapters; the session-facing state
  and Noisy backend also accept the service Session namespace.

Noisy retention and active-owner accounting belong to the shared cache, not
a temporary invocation bridge. A new request can bind retained history through
a new matching plan. Two active invocations cannot own the same namespace.
A block table can be released after computation and communication complete. A persistent session keeps its table until reset or close. A ring entry can be overwritten after the plan no longer reads it.
Failed transfer waits leave storage and pending work intact for cleanup retry.

Clean-history policies retain block tables. Same-Step uses one Plane per denoise step when configured and copies the clean sink into every Plane. A persistent single-chunk bootstrap produces the sink for later requests. Initialization budgets include every Plane.

Service Session lifecycle is reused, not reimplemented here. `kv_request_binding`
resolves typed ticks before legacy extra arguments, providing the same owner,
reset/close flags and generation position to Runner and Pipeline.

## Compute plans and batches

`ComputePlan` provides bounded rank-local task lookup for both `CellPlan` and
`ChunkStepPlan`. Backend-specific dependency generation and communication stay
with the corresponding plan/executor. The main diffusion runner owns the chunk
executor, which advances through the penultimate denoise step and yields before
the interaction boundary. The AR runner opts in to that grouping and keeps
request preparation and Session binding around the whole call.

`ExecutionBatch` owns ordered `BatchMember` values: request identity, computation
position, inputs, KV view and result-row count. It checks unique members and
maps exact result counts/rows back to their owners before state publication.
The mainline Stepwise core and Cell executor use this common boundary without
replacing `InputBatch` tensor preparation or model numerical updates.

CausVid groups compatible requests from one admitted Request batch and runs
one Cell loop for each compatible group. Each request owns conditioning,
sampler, seed, latent progress, KV views and outputs. Activation packets carry
member coordinates. Equal token counts alone do not establish compatibility:
activation shape, schedule structure and topology also have to match.
Same-Step and remote stream-decode groups remain serialized where their
current protocols cannot safely multiplex members. Output order matches input
request order. Failure visits all created decode jobs and touched owners,
without discarding unrelated history.

Each compatible Wan group now executes one transformer tensor forward per Cell
tick. Latent embedding, conditioning projection, RoPE, QKV projection, attention
normalization, block MLP and output projection process the member batch together.
Each member still owns its own sampler, seed, latent progress, KV view and output
row. Paged KV reads and writes remain per member because each request owns a
different physical pool; no cache layout conversion or pool copying is done.
Different activation shapes, schedules or topologies remain serialized, and
Same-Step and remote stream-decode groups remain serialized where their current
protocols cannot safely multiplex members. Output order matches input request
order. Failure visits all created decode jobs and touched owners without
discarding unrelated history.

This is static within-request-batch fusion for compatible members, not dynamic
in-forward admission or intermediate video delivery. CUDA validation on four
A100 ranks confirmed a real B=2 CausVid forward under the default Latest-KV
topology, plus Same-Step and Session flows on the same four ranks.

## Scope and verification

CPU regressions cover shared block and native strided storage views, both real
cache pools, retention through a fresh invocation, publication ownership,
invalid/stale tasks, computation/consumer/history reclamation gates,
transfer-wait retries, chunk boundaries, member row mapping, CausVid batch
equivalence and failure isolation, and StagePool affinity.
Manager regressions also cover MoT prefix publication through the common
lifecycle, AR runner allocation routing, partial CFG-branch initialization
rollback, window and segment history release, shared block-table and Plane reuse,
and retryable NoisyKV release through the shared manager.
CPU tests do not validate distributed NCCL ordering, real model quality,
throughput or long-running stability.

[`test_scheduler_grants.py`](gh-file:tests/diffusion/ar_diffusion/test_scheduler_grants.py)
exercises a separate CPU process, engine and executor routing, segmented
reuse, NoisyKV batch continuation, stale grants and lost completion replies.
Same-session service queuing and distributed validation of the grant protocol
remain separate work.
