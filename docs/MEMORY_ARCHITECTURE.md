# Memory architecture

Updated: 2026-10-14 (v2 rewrite; describes what is implemented, not what was
planned)

## What the system is

Local, durable memory for coding sessions: typed instances (the v2 ontology),
stored as graph nodes in one SQLite database (with a JSON fallback), indexed by
FTS5 full-text search and 22%-coverage embeddings, recalled each turn through
two tiers with a skill-linkage layer on top.

Three storage layers cooperate:

| Layer | Purpose | Where |
|---|---|---|
| Ontology (v2 types) | What a memory *is*, which drives decay, TTL, extraction methods and scoping | `crates/jcode-memory-types/src/ontology.rs` |
| Graph (nodes + edges) | Identity, links between instances, provenance, tags | `crates/jcode-memory-types/src/graph.rs` |
| Indexes (FTS5 + embeddings) | lexical and semantic lookup for the retrieval stages | `jcode_fts_*` tables, optional `embedding` field |

## The v2 ontology

Types: `env_fact` (30-day TTL), `contract`, `process_rule`, `observation`
(90-day TTL, the residual bucket), `preference`, `entity`, `correction`,
plus `goal:...` / `skill:...` **link nodes**, which are indexes of external
artifacts, not memories: they skip write reconciliation, TTL GC and clustering,
and only inject their bounded pointer line.

`MemoryCategory` carries the v2 types as real enum variants (`EnvFact`,
`Contract`, `ProcessRule`, `Observation`). Older string-shaped rows
(`Custom("env_fact")`) are canonicalized into variants by
`prepare_for_write` on load/write, so stores converge without a migration.

### Edge kinds and ontology ownership

The memory ontology declares the six semantic relationships: `has_tag`,
`in_cluster` (deprecated, no producer), `relates_to`, `supersedes`,
`contradicts`, `derived_from`. Two additional `EdgeKind` variants,
`contains` and `next_step`, are **structural skill-index edges** produced by
`crates/jcode-base/src/skill/skill_index.rs` for `skill:` artifact mirrors.
They are intentionally outside the memory ontology relationship table and must
not be treated as user-memory semantics by validation or traversal.

## Recall: two tiers

**Tier 1 (L1, local, default-on)**: `score_l1_relevance` scores every
lifecycle-retrievable instance from the query: anchor match (`subject_key`
contained in the normalized query) → 1.0, tag hit → 0.6, two-plus term overlap
→ ≤0.5.
Threshold `L1_MIN_SCORE = 0.34`, top `L1_MAX_RESULTS = 3`.
Used when the judged path is unavailable (`agents.memory_l1_recall`, default
true). It needs no credentials, no LLM and no embedder.

Automatic L1 excludes artifact link nodes (`goal:` and `skill:`) and their
derived `::step:` / `::code:` parts. Skills stay reachable through one bounded
`# Available Skill` pointer appended by `l1_relevance_result`, and through
explicit search, but they no longer occupy the three memory slots.

Retrieval eligibility is defined by `MemoryEntry::is_retrievable_now()`:
`active == true`, `lifecycle.status == active`, not `deprecated`, and inside the
effective window. L1, graph ranking, JEV candidate collection, injection and
ambient promotion all use this predicate. `active` remains an independent
retrieval gate, so a superseded memory can keep `lifecycle.status = active`
while `active = false`; that combination is intentional and is not lifecycle
drift.

L1 fills unused result slots with direct `relates_to` neighbours whose weight is
at least `L1_LINK_MIN_WEIGHT = 0.65`. This reuses the conservative edges created
by link discovery, never traverses tag edges, and never exceeds
`L1_MAX_RESULTS`, so expansion cannot widen the injection budget.

**Tier 2 (Jev-judged)**: scoped candidates (BM25 prefilter to
`MAX_JEV_RECALL_CANDIDATES = 72` when the store exceeds it) are sent to Jev's
typed Decisions API as `noul` questions; answers above
`memory_jev_threshold` (default 0.8) are injected, max 5, no padding. A failed
batch invalidates the whole selection; there is no fallback mid-request - the
agent falls back to Tier 1 on the *next* turn.

Skill pointers: when L1 (or the query alone) matches a `skill:<name>` mirror
that was not already selected, a one-line `# Available Skill` hint is appended
so the model learns "this workspace already has a procedure for this".

Read feedback: every actually-injected memory gets `access_count += 1`
(`record_retrievals`, detached task). This feeds TTL refresh
(`touch()`), confidence decay with access boost, and the ranking prior.

Recall composition is measured with
`python3 scripts/memory_recall_report.py [--days 7] [--json]`. It classifies
injected slot ids into real memories, skill roots, skill parts and goal
pointers, and prints only counts and ids, never stored memory bodies.

## Write path (how a conversation becomes memory)

Triggered per fresh user turn into the async coordinator and at **session
finalize** (the only lifecycle event measured to fire in practice). The
finalize maintenance runs even without any LLM:

1. `noise_reason` gate rejects extraction noise (too-short, bare identifiers,
   tool payloads, commit hashes) - errors for LLM-extracted rows only.
2. `prepare_for_write`: derive `subject_key` (api/file/host/mr/task), sanitize
   tags, canonicalize categories, demote identity-less entities.
3. `reconcile` decides the relationship with the existing store by lexical
   similarity (deterministic, no embedder):
   `Contradict` (conflict) → `Reinforce` (≥0.85 restatement, +strength, no new
   row) → `Supersede` (≥0.5, same anchor or correction, authority ≥ existing:
   new row + supersedes edge, old archived) → `Relate` (≥0.3, relates_to edge)
   → `Insert`.
   Authority order: `UserStated 5 > StructuredMapping 4 > RuleExtraction /
   SkillInvocation 3 > LlmExtraction 2 > RuleInference 1`. An LLM paraphrase
   can never replace a user statement.
4. On save, FTS5 indexes are refreshed; links and tags become graph edges.

### Maintenance at finalize

- **TTL GC** (`gc_expired_memories`): archive instances whose type TTL elapsed
  since `updated_at`. `touch()` on injection restarts the clock. Expired
  instances cited by an installed skill's `declared_evidence` /
  `resolved_evidence` are retained, so a skill's evidence board cannot shrink
  silently while the skill still looks valid.
- **Local reclassify** (`reclassify_project_store(apply=true)`): deterministic
  classifier for residual rows (procedures → contracts → env facts).
- **Locator backfill** (`jcode memory locator-backfill [--apply]`): fills a
  missing provenance locator from evidence already on the instance - the last
  reinforcement (`session:<id>#<index>`), then a `session_*` source, then any
  other source (`source:<value>`). It never invents a locator; rows with no
  source and no reinforcement are reported as skipped. Dry run by default.
- **Duplicate merge** (`jcode memory dedupe [--apply]`): groups active instances
  whose content is identical after normalization. The most authoritative, most
  confident, most used row becomes canonical; duplicates contribute tags,
  subject key, metrics and graph edges, then are archived with a reason naming
  the canonical id. Nothing is deleted. Rows that only share a `subject_key`
  are deliberately not merged - one API route legitimately carries many
  distinct facts.
- **Skill distillation** (`distill_skill_evidence`, once per day per machine):
  see the next section.

## Skill linkage (memory ↔ skills)

Skills are files (`SKILL.md`); memory only mirrors and evidence-boards them.
Both halves are implemented:

- **Skills → memory**: `sync_skill_memory_mirrors` (finalize) writes a
  `skill:<name>` link node per loaded skill - global skills into the global
  store, project-local skills into that project's store. The mirror content is
  a ≤200-char pointer; the full body lives in `search_text` (match-only).
- **Memory → skills**: `collect_skill_evidence` walks every store, groups
  `process_rule` (weight 1.0) and `correction` (weight 2.0) instances by
  canonical `subject_key`, requires `evidence ≥ 3` across `≥ 2 stores`, and
  writes a draft `SKILL.md` to `~/.jcode/skills/.proposals/`. Nothing is
  installed silently.
- **Acceptance** (`jcode memory skill-accept <draft>`): installs the draft
  verbatim into the skills dir, deletes the draft, writes the mirror node with
  `skill:<name> -derived_from→ mem_*` edges for evidence ids that exist, and
  records one `SkillInvocation` row. Refuses drafts without evidence and never
  overwrites an installed skill.
- **Invocation loopback** (`record_skill_invocation`): every skill run records
  `id = skill-invocation:<name>` with `ExtractionMethod::SkillInvocation`
  (authority rank 3), idempotent per skill. Starting a skill also touches the
  evidence rows that justified it, keeping the action side of the loop from
  ageing out the knowledge side.

## Storage layout

- SQLite backend (default, `sqlite-gvec`): `~/.jcode/memory/backend-sqlite/gvec.sqlite`,
  one graph per project hash plus a global graph, `jcode_fts_*` index tables,
  `jcode_graph_meta` for last-saved provenance.
- The replace-all `save()` path runs inside `BEGIN IMMEDIATE` / `COMMIT`. It
  drops every node and edge before rewriting a store, so a non-transactional
  failure halfway through truncated two stores by 346 active memories during a
  maintenance pass. A failed save now rolls back and leaves the previous
  snapshot intact.
- Legacy JSON layout (`memory/global.json`,
  `memory/projects/<hash>.json`) is still readable; a one-time migration
  imports a non-empty JSON store into an empty SQLite one and renames the
  source.
- Embeddings: `embedding` (384-dim) written historically and by opted-in
  builds; recall does not require them (the Jev path predates and ignores
  them; the L1 path never used them).

## Provider access (Tier 2 only)

`auto` picks the first configured route: Jcode subscription (requires live
`capabilities.memory_jev` from `GET /v1/me`), OpenRouter, TypeSafe,
AI/ML API. No fallback across routes on failure. Batches ≤ 24 memories /
64 KiB; 60-second whole-selection deadline; UTF-8-bounded context (8 KiB).
Any failed batch invalidates the whole selection.

## Learning vs recall

Extraction (periodic / finalize; optional, `memory_sidecar_enabled`) writes
through the reconcile pipeline above. **Recall never depends on extraction:
a machine with no credentials recalls nothing from Jev, still gets L1 hits.**

## Privacy

Storage is local. Tier 2 sends the focused query plus candidate memories in
the selected scope to the selected provider; disabling memory or setting
`memory_l1_recall` without a Jev route keeps recall fully local. Do not store
secrets in memory.

## Runtime ontology (added 2026-10-29)

The ontology is now stored beside each memory graph (`GraphMetadata.ontology`),
not only compiled into the binary. A reflection pass can propose an
`OntologyPatch` (`memory` tool action `ontology`, or
`jcode memory ontology ...`), and applying it runs deterministic data
migrations before installing the new definition. See
[MEMORY_ONTOLOGY_RUNTIME.md](./MEMORY_ONTOLOGY_RUNTIME.md).
Project overlays, layered composition, governance and failure modes are
described in detail in
[MEMORY_ONTOLOGY_DESIGN.zh.md](./MEMORY_ONTOLOGY_DESIGN.zh.md).

## Update governance (added 2026-11-08)

Governed remember and extraction writes pass a confidence and confirmation
policy before mutating a graph:

- For probabilistic provenance, `>= 0.9` admits; `0.7-0.9` admits with a
  `[needs review]` badge; `< 0.7` goes to the durable review queue instead of
  being stored. Direct user statements and structured mappings bypass the
  confidence tier because their confidence describes extraction certainty, not
  authority.
- Destructive changes to an existing critical row, authoritative overwrites,
  status loss, and authoritative contradictions require confirmation.
  Rejected or parked writes leave the old value active.
- Extraction batches that would change more than five rows, or more than 20%
  of an active category, are parked with a G4 `BatchChange` gate. G4 applies to
  mutations of existing rows (`supersede`, `contradict`, `reinforce`), not to
  additive `insert` or `relate`, which cannot destroy data. This is a
  category-level diff today, not a per-property comparison.
- Review items live in `<jcode_dir>/memory/reviews/pending.jsonl`; resolve
  them with `jcode memory review list|accept|reject|defer`. Accepting a
  `relate` item now stores the new memory and adds `relates_to` edges to the
  old target and to the reconcile neighbours, using the originally computed
  similarity as the edge weight instead of inserting an unlinked duplicate.
  `jcode memory review triage [--json]` groups the pending queue by action,
  gate and project without dumping every item.
  `jcode memory review accept-batch --actions reinforce,relate --max N
  [--min-confidence 0.8] [--min-similarity 0.4] [--project PATH] [--apply]`
  dry-runs by default and skips items whose target disappeared or whose new id
  already exists; it never overwrites an existing memory.
  `jcode memory review prune-stale [--apply]` rejects only those already-applied
  or missing-target items and changes no memory graph.
- `jcode memory health` reports type distribution, contradictions,
  `duplicate_contents` (true merge targets), `duplicate_subjects` (shared
  anchors, not duplicates), missing provenance/locators, review backlog and
  extraction source health. Link mirrors and `skill-invocation:` execution logs
  are excluded, so their missing locators do not look like knowledge gaps.
  `jcode memory source status|resume` controls the extraction pause.
  A confidence pause requires two consecutive degraded non-empty batches, so
  neither one low-confidence transcript nor an empty transcript stops
  extraction. A paused source probes again after six hours, and a successful
  non-empty batch clears the pause. The `memory` tool exposes the same manual
  recovery as `{"action":"health","extraction_action":"resume"}`.
- `jcode memory links discover` reports conservative `relates_to` candidates
  from exact `subject_key` matches and shared-tag Jaccard. It is dry-run by
  default and writes only with `--apply`, capped at three new links per memory
  and 200 per pass. A reviewed report can be replayed exactly with
  `jcode memory links apply --path <report.json> [--apply]`; suggestions whose
  endpoints no longer exist are counted as missing instead of guessed.
- `jcode memory storage audit` compares the legacy
  `memory/projects/*.json` snapshots with the active backend graph.
  `jcode memory storage legacy-merge [--apply]` adds memories and incident
  edges that exist only in those snapshots; existing backend memories are never
  overwritten. `--repair-edges` additionally backfills missing tags and
  non-tag edges for memories that already exist in both graphs. After a
  successful merge, `json_only_memories` is zero.
  `jcode memory storage quarantine-legacy --apply` renames only snapshots that
  are strictly smaller than an existing backend graph; JSON files that are the
  only surviving copy are never touched.
  If a backend save fails, the graph is written to
  `memory/recovery/projects/<hash>.json` (or `memory/recovery/global.json`) and
  the save returns an error; failed writes no longer masquerade as canonical
  legacy JSON stores.
- Skills have a v2 manifest contract (version, status, triggers, inputs,
  allowed tools, preconditions, effects, validation, changelog, provenance)
  while remaining backward compatible with legacy `SKILL.md` files.
  `jcode skill list|show|validate|update|rollback|history|health` manages
  snapshots under `.history/<name>/`; L3 contract changes need `--confirm`.
- Distilled skill proposals are scored by evidence diversity, positive and
  negative feedback and recency, capped per pass, and expired after 30 days.

## Implementation map

- `crates/jcode-memory-types/src/{lib,graph,ontology,instance,reconcile}.rs`:
  types, graph, ontology, provenance, write reconcile.
- `crates/jcode-base/src/memory.rs`: manager, recall tiers, GC, distillation.
- `crates/jcode-base/src/memory_jev.rs`: Jev Decisions client and batching.
- `crates/jcode-base/src/memory_agent.rs`: async coordinator, finalize.
- `crates/jcode-base/src/memory/pending.rs`: scope-bound injection and
  retrieval writeback.
- `crates/jcode-base/src/memory/review.rs`: review queue and health counters.
- `crates/jcode-base/src/memory/source_health.rs`: extraction batch health.
- `crates/jcode-base/src/skill.rs`: manifest v2, validation/diff, mirrors,
  invocation records, acceptance, snapshots and rollback.
- `crates/jcode-base/src/code_ontology.rs`: design-time code/ontology bridge.
- `crates/jcode-app-core/src/tool/memory.rs`: the `memory` tool surface.
- `crates/jcode-app-core/src/tool/skill.rs`: the `skill_manage` tool surface.

## Known gaps (tracked in the landing record)

- `supersedes`/`contradicts` edges: the reconcile branches are wired and an
  all-store health scan now reports 271 detected contradictions, so they are
  no longer absent. A manual sample contains lexical pairs that are not real
  conflicts, so the count is a detection metric, not a quality metric; per-store
  relevance review is still required before surfacing them as truth.
- Review gates only apply to new writes: existing rows were not retroactively
  marked `needs_review`, and the review queue is empty on migrated data.
- `memory_judge_metrics` auto-disable: driven by the judged path; on a machine
  whose judge never runs, the metric stays silent by design.
- macOS/Windows behaviors of the runtime are untested on this machine.

Historical references: `docs/plans/MEMORY_GRAPH_PLAN.md` (graph-rerank
proposal, partially implemented), `docs/plans/MCP_SKILLS_PLAN.md`. The
update-governance design record is
[`plans/MEMORY_SKILL_UPDATE_PLAN.md`](plans/MEMORY_SKILL_UPDATE_PLAN.md).
