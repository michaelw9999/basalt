# Attention over shared physical prefixes

Session admission can restore a prefix once and map its immutable KV pages into several independent virtual ranges.
Cooperative attention uses that physical identity to share staging inside an existing decode window. Sessions retain
their own queries, selections, positions, masks, running attention state, outputs and continuation state. Admission,
draft budgets and the ordering of requests are unchanged.

## Physical certificates

`ElasticArray::shared_prefix_with` compares the owners of physical mappings at matching byte offsets. Equal virtual
addresses are not evidence of sharing. A `BackingPrefixCache` stores a byte extent and two mapping epochs; it retains
no page owners and therefore changes neither reservoir lifetime nor physical-memory accounting.

New allocation lifetimes, trim, sharing and privatization invalidate epochs before a mapping can change. A failed
mapping operation also invalidates its certificate. Private append cannot extend an already certified shared prefix.
The cache keeps the complete common extent, independently of the current caller's requested bound. Epoch exhaustion
disables certificate reuse instead of wrapping to an old identity.

`KvArena` additionally checks array identity, tenant offset, page geometry and resident layout. The verifier converts
shared byte extents into complete logical cells separately for K codes, V codes, their scales and pooled indexer keys.
Grouped layer strides are included. Bounds are clamped below every position the new window may write; indexer bounds
include only complete pooled blocks. Ring and streamed layouts do not acquire these certificates.

The first lookup after a mapping change can scan physical extents. Subsequent lookups compare epochs. Planning visits
active slot pairs and a fixed number of buffer components, without traversing context pages on every decode round.

## Execution schedule

The QSA verifier pairs existing rows from different sessions at the same speculative ordinal. It prefers the longest
certified common prefix without reordering rows or waiting for another request. Attention cooperation currently covers
resident INT8 and NVFP4 pools with eight query heads per KV head and a head dimension of 256.

Each original 128-entry span contains four 32-entry tiles. For corresponding tiles of a pair, a bounded union records
the raw-load owner of each selected cell. A component is reusable only when logical cell, canonical physical page
index and certified component extent agree. Matching raw codes with private scales still use each session's own scale.
NVFP4 scales are part of the raw code row.

The owner stages eligible raw data once. Both rows gather their original entry ordinals from the shared expanded tile.
Each retains its original two-warp partition and private tensor-core accumulators. Asynchronous K/V transfers overlap
with computation using separate raw buffers and alternating metadata maps. Barriers protect the expanded tile and its
later reuse for the existing warp-combine buffer. No attention-score matrix is written to global memory.

A small preparation kernel counts actual reusable components per span. Cooperation requires at least a tile of saved
code bytes and a payload saving greater than the bounded metadata-work estimate. Zero or insufficient overlap uses
the ordinary span kernel, including its existing same-session row packing. Flags occupy validated unused space in the
existing attention scratch allocation. This work floor is analytical; it is not a measured latency crossover.

The 128-dimensional pooled indexer reuses a common key in registers while its existing CTA iterates query rows. Each
query computes and reduces its own scores. The partial block's private key is never reused. Top-K selection remains
unchanged. Other indexer dimensions and unsupported attention formats use their existing kernels.

## Numerical contract

For one query and a set of selected entries X, define

\[
m_X=\max_{j\in X}s_j,\qquad
\ell_X=\sum_{j\in X}e^{s_j-m_X},\qquad
a_X=\sum_{j\in X}e^{s_j-m_X}v_j.
\]

Disjoint sets X and Y combine as

\[
m=\max(m_X,m_Y),\quad
\ell=e^{m_X-m}\ell_X+e^{m_Y-m}\ell_Y,\quad
a=e^{m_X-m}a_X+e^{m_Y-m}a_Y,
\]

with output a/ell. Empty sets contribute zero without evaluating an indeterminate difference of infinities. The
base-two implementation applies the same law after scaling scores by log2(e).

This identity permits separate prefix and tail processing over real numbers. Floating-point reassociation can change
results, so cooperative staging preserves the existing tile boundaries, four KQ accumulation chains, pairwise sums,
exponentials, probability rounding, warp merge and span merge. Shared and private entries remain in each row's original
arithmetic order. `VerifyRow` implements that arithmetic once for both staging paths.

The bounded union does not reorder a selection, add an entry, reduce Top-K or deduplicate mathematical contributions.
Repeated entry ordinals still contribute as before. Overlap in different ordinal tiles or spans is deliberately not
reused. Attention work units contain two rows; larger batches contain several independent pairs. Indexer reuse can
span more rows within its existing CTA. Extending those work units requires separate resource and numerical evidence.

## Captured graphs and lifecycle

Each verifier owns fixed mapped staging and device tables. The selected graph copies current certificates on every
replay. Graph keys include the layers using cooperative attention or indexer execution; session membership and physical
prefix lengths are data, not captured host decisions. A rewind, replacement or remap is re-evaluated before replay.

A pipelined window may use only held graphs, including both commit graphs. It selects the requested cooperative
variant when held, otherwise a held ordinary variant. It never makes graph room or captures inside that path. A
reservation that drains the pipeline restores the existing serial staging behavior. Existing refusal when a staged
worker would need to drain itself remains an error rather than a self-wait.

Under memory pressure an older variant of the same row count can be released without discarding its still-valid commit
graphs. Teardown destroys graphs before releasing their device tables or mapped staging. No certificate retains a
physical page after its last session mapping is gone.

## Qualification

- `backing_prefix_test` checks epoch lifetime, wrap behavior, cache bounds and strided row conversion on the CPU.
- `qwen4exp_cooperative_plan_test` checks physical predicates, pairing, selection geometry, the work floor, graph
  readiness, independent softmax states and preservation of every original ordinal.
- `elastic_array_test` and `kv_arena_cow_test` exercise actual device mappings and reservoir ownership.
- `qsa_cooperative_parity` compares native partial states, attention, gated outputs, quantized outputs, indexer scores
  and Top-K IDs against the ordinary path. It separately checks a double-precision mathematical reference, grouped
  layouts, private scales, asymmetric windows, remapping, refusal, destruction and graph replay.
- `--diag-batch-check` exercises real session checkpoints and distinct continuations through `decode_batch`. Its native
  trace/ref mode compares full logits, native log probabilities and row identity between builds. Instrument the control
  and candidate with the same diagnostic implementation.
- `tests/program/cooperative_attention_gpu.py` runs warmed request waves through the production Python scheduler in
  ABBA order. It records raw requests, logs, residency evidence and sampled device power. Native diagnostic qualification
  is separate from request-wave comparisons of the protocol's rounded probabilities.

The kernel fixture can time attention, indexer and their combination, with ordinary and cooperative execution in ABBA
order. Its byte counts describe requested staging. Actual DRAM traffic can already benefit from L2, and must be measured
independently. An eviction-buffer experiment does not itself establish a cold cache. Compiler resources and instruction
counts do not establish achieved occupancy, numerical parity or a speedup.

Compare complete decode windows and request latency alongside kernel time. Preserve model, expert residency, sampling,
power limit and toolchain for isolated comparisons, then test automatic placement separately. Report failed or unfitted
contexts as unexecuted. A new speed claim requires hardware results; CPU checks and CUDA compilation do not substitute.
