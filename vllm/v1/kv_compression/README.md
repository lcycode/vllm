# KV compression backend

This directory owns ActKV/PaceKV policy behavior and their integration with the
vLLM KV allocator. The migration target is upstream **v0.34.0**. Compression
currently targets single-GPU CUDA generation with eager execution, synchronous
scheduling, and FP16/BF16 full FlashAttention. Supporting another execution mode
requires validating its page ownership and observation lifecycle first.

## Boundaries

| Module | Knowledge it owns |
| --- | --- |
| `policy.py`, `methods/` | Which queries to observe, scores, budgets, survivor selection, and policy diagnostics. ActKV owns action-region decisions; PaceKV owns logical-history and turn-end budget rules. |
| `worker.py` | Runner data layout, logical-to-resident addressing, observation delivery, physical compaction, and device completion before page reuse. |
| `attention.py` | Obtaining Q and LSE from the same attention operation only when an observer is active. |
| `scheduler.py`, `allocator.py`, `schedule.py` | Allocation limits, active/idle page ownership, exact-prefix continuation, and reclamation under pressure. |
| `pages.py`, `kernels/` | Physical cache access and tensor operations, with reference implementations. |
| `inputs.py`, `markers.py` | Validating request metadata, DP session affinity, and labeling the prompt actually rendered by vLLM. |
| `monitoring/` | Structured JSONL event logging (`event_log.py`), passive native FullKV tracing (`tracing_scheduler.py`), and offline snapshot diagnostics (`diagnostics.py`). |
| `tp.py` | Tensor-parallel score all-reduce and per-rank physical KV metric aggregation. |

Keep upstream edits at the lifecycle points that supply these modules with
information. Upstream callers must not know ActKV scores, PaceKV budget formulas,
event dictionaries, or retention rules. Serving requests use standard messages,
tools, and tool results; policy and budgets are configured at server startup.

## State and positions

Logical token positions include forwarded tokens that have since been evicted.
Resident slots count only KV still stored. Compaction changes resident slots and
page tables; it never rewinds input positions or RoPE positions. A final sampled
token has no KV until it is forwarded and is excluded from a parked prefix.

```text
new request -> new policy + prompt layout -> active session
exact matching prefix -> claim idle pages + policy -> active session
active -> append forwarded tokens -> observe selected queries -> sample
active -> policy selection -> copy survivors -> apply_keep -> release pages
normal completion -> finish_turn -> synchronize -> idle snapshot
prefix miss / lost snapshot / preemption -> full logical-history prefill
failed physical copy -> synchronize -> discard affected session
```

An idle snapshot exclusively owns its pages. Each session key maintains a bounded
multi-branch LRU snapshot pool (matching the longest exact prefix first) so
auxiliary helper requests sharing a session header do not overwrite an active
long-horizon trajectory. A page may be reassigned only after all model writes and
survivor copies complete. A failed copy may have modified some layers, so the
affected session must be rebuilt. Prompt chunks and role transitions do not
constitute a completed model turn.

For a concrete example matching the CPU contract tests, use PaceKV with
`history_blocks=1`, `recent_turns=0`, `capacity=16`, `watermark_ratio=None`,
`ranking="recency"`, two fixed tokens, and allocator blocks of two tokens. These
deliberately small numbers illustrate state changes; they are not recommended
experiment settings.

| Point | Logical forwarded length | Resident slots | Full-attention allocator pages per group |
| --- | --- | --- | --- |
| Before the turn-end decision | 10 | 10 | 5 |
| After retaining `[0, 1, 6, 7, 8, 9]` in each full-attention layer | 10 | 6 | 3 |
| After an exact continuation forwards three new tokens | 13 | 9 | 5 |

At the first decision, eight nonfixed tokens (`M = 4` physical blocks) have been
seen. Their block budget is `1 + floor(1 * ln(4 / 1)) = 2` blocks (`4` slots),
so four nonfixed tokens (`2` whole blocks) are removed. The two fixed tokens and
the newest base block survive. The eviction offset is `10 - 6 = 4`; the next
capacity boundary is logical position `10 + 16 - 6 = 20`. A final sample at
position 10 has no KV in the snapshot. If the next prompt matches the ten-token
forwarded prefix and adds that sample plus two tool-result tokens, only those
three suffix tokens are forwarded. Their RoPE positions are 10, 11, and 12, and
their resident write slots are 6, 7, and 8. New pages must be allocated before
these writes; freed page contents are not part of the resumed history.

## Policy contract

Implement `KVCompressionPolicy`; reuse its defaults for unused observations and
events. The public lifecycle is:

1. Bind cache geometry, optional client markers, and the rendered prompt.
2. For policies with `tracks_forward=True`, call `append` with a contiguous
   logical range. `wants_query` selects decode observations and `wants_layer`
   selects which full-attention layers emit Q/LSE; all selected layers arrive
   before `end_query`.
3. Deliver sampling logits only when requested. `on_sample` observes the new
   token before its forward. `finish_turn` handles normal request completion.
4. At a scheduler limit or allocation pressure, call `select_event`.
5. Validate and move the returned sorted indices, then call `apply_keep`.
6. Call `record_compaction` with actual allocation measurements and obtain the
   next logical limit through `next_boundary`.

The selection tensor has shape `[full_attention_layers, retained_tokens]` and
indexes the **previous resident slots**. Rows may choose different tokens, but
each row preserves the protected prefix. `None` means no physical move.
`record_compaction` can still record a decision that keeps all tokens; it consumes
the pending decision once. The worker does not read or mutate policy event
storage, budget configuration, or internal scheduling fields.

Add a new method by implementing only its required policy callbacks and using
its class import path in server configuration. Keep scoring and selection in
`methods/`; reuse the worker's page movement and session lifecycle. Avoid a new
class for each callback or mode when one policy can hide the decision.

The public scheduler protocol is the `ScheduleOptions` TypedDict in
`schedule.py`, returned by `scheduling()`:

| Setting | Current meaning |
| --- | --- |
| `None` | Sample-driven selection, used by ActKV. |
| `capacity` | PaceKV turn-end decisions; the soft watermark, session capacity, and pool pressure may require earlier reclamation. |

Lengths and capacity use token positions, while page counts describe physical
allocations. Built-in policies validate their configuration before returning
this record. TypedDict provides field/type declarations without runtime
validation of third-party implementations; a custom policy must supply a valid
positive capacity. Supported `select_event` reasons are `step`, `watermark`,
`capacity`, and `pool_pressure`. A selection that preserves all tokens does not
promise that the next allocation will fit.

Changing this public scheduling contract can require scheduler changes. Changing
scores, retention budgets, or the next boundary does not: active compaction,
parked-session reclamation, and turn completion all carry the policy's
`next_boundary()` result back to the scheduler. The scheduler does not
recompute the policy's budget formula.

## Reviewing the upstream diff

From the fork root, inspect project-owned and upstream changes separately:

```bash
git diff v0.34.0 -- vllm/v1/kv_compression
git diff --stat v0.34.0 -- . ':!vllm/v1/kv_compression'
git diff v0.34.0 -- . ':!vllm/v1/kv_compression'
```

For each upstream hunk, identify the lifecycle event requiring it, explain why
an existing extension point is insufficient, and verify the disabled-compression
path retains native behavior. A policy change should normally stay inside this
directory. Reviewers should explicitly ask whether a change reduces overall
complexity and whether a new policy would require touching its callers.

The v0.34.0 port uses these eight upstream handoffs:

| File | Required lifecycle handoff | Compression disabled |
| --- | --- | --- |
| `v1/engine/core.py` | Select the compression scheduler and bind the initialized executor RPC. | Native scheduler selection; no compression RPC. |
| `v1/core/sched/scheduler.py` | Allow a cache-manager subclass and split forwards before policy boundaries. | Native manager; forward limit returns the original count. |
| `v1/worker/gpu/model_runner.py` | Supply the batch, completed attention metadata, logits, and resolved samples. | All adapter branches remain inactive. |
| `v1/attention/backends/flash_attn.py` | Deliver Q and the LSE from the same selected attention forward. | Original warmup-aware attention call. |
| `renderers/online_renderer.py` | Label the prompt after real chat-template rendering. | No labeler or request modification. |
| `v1/engine/input_processor.py` | Validate and transfer labels after cloning sampling parameters. | The helper returns without changing parameters. |
| `inputs/engine.py` | Declare optional rendered token spans. | Field absent. |
| `v1/outputs.py` | Carry request IDs selected for synchronous compaction. | Field defaults to `None`. |

Responses/Messages conversion, DP routing, native request objects, and output
processing retain upstream implementations. SWE-specific HTTP tracing is not part
of the compression backend.

## Compaction implementation

Serving uses `pages.compact_layer` for ordered survivor movement across full-attention
pages, and `kernels/lse_attn.py` for in-place LSE attention recovery.

ActKV implements the paper's growing confidence budget; the bidirectional shrink
extension has been removed. Offline clients can read parked-session statistics
through `SnapshotStatsWorkerExtension.actkv_snapshot_stats`.

## Validation

Historical validation on 2026-12-04, before the dead-code cleanup:

| Check | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | 215 passed, 18 skipped. |
| Native scheduler, HTTP, and runner suites below | 41 passed: 26 scheduler/ownership, 10 HTTP, 5 cache-layout/addressing. |
| Parent Ruff and scoped fork Ruff | Passed. |
| Fork diff whitespace and changed Hope shell syntax | Passed. |

The native suites used an isolated Python 3.12 environment with vLLM's service
dependencies and CPU tensors in place of the external GPU worker. The local
source checkout has no compiled CUDA extension. Run these with an environment
containing the matching vLLM dependencies (`PYTHON` selects that interpreter):

```bash
PYTHONPATH=vllm-src "$PYTHON" -m pytest -q --confcutdir=vllm-src/tests/v1/core \
  vllm-src/tests/v1/core/test_kv_compression.py \
  vllm-src/tests/v1/core/test_kv_compression_http.py \
  vllm-src/tests/v1/core/test_kv_compression_runner.py
```

HTTP coverage includes strict tools, per-token streaming, Chat Completions,
Responses, Messages, and compression disabled. A separate stored-Responses
regression confirms the upstream non-Harmony history path omits function calls:
both enabled and disabled runs cold-start with zero cached tokens when the
client sends only the tool result. Explicitly returning the original call
preserves the tested exact prefix. No Responses conversion code was patched.

These checks do not establish CUDA kernel correctness/performance or real
Codex/Claude Code behavior in Harbor. No GPU evaluation or remote deployment was
started. The existing CUDA page-reuse/logits and generation tests still require
a matching CUDA build before deployment or performance claims.
