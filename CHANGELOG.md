# Changelog

All notable changes to icelake are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[PEP 440](https://peps.python.org/pep-0440/).

Release notes are assembled from fragments in `changelog.d/` with
[towncrier](https://towncrier.readthedocs.io/). To add an entry, drop a
`<issue-or-name>.<type>.md` fragment into `changelog.d/` where `<type>` is one
of `security`, `removed`, `deprecated`, `added`, `changed`, `fixed`.

<!-- towncrier release notes start -->

## [1.0.0-beta.6](https://github.com/nulzo/icelake/tree/v1.0.0-beta.6) - 2026-12-30

### Added

- Use `graph.interaction_facts` for audience-checked contact evidence and `graph.knowledge_paths` to inspect distinct actions between the same endpoints. Source snapshots can retain a known reply parent in `reply_to_message_id`. Upgrade all readers and writers together because older strict readers can reject this field.

### Changed

- Extraction now checks each proposed fact and directed relationship against its cited messages before saving it. This adds metered citation requests by default. Reconciliation also checks that new evidence supports the existing wording before replacing citations. Review older records separately.

### Fixed

- Bind speakers and mentions to cited turns, reject reversed reports and avoid linking person entities through ambiguous or partial member names.


## [1.0.0-beta.5](https://github.com/nulzo/icelake/tree/v1.0.0-beta.5) - 2026-12-30

### Changed

- Automatic retirement records the reason in fact history and removes expired, pruned or forgotten evidence from active relationships. MongoDB forgetting now reaches records beyond the first 5,000.

### Fixed

- Graph searches look past inaccessible and stale evidence before choosing paths, prioritize nearby members and show one path per destination. Preferred names now work on complete histories of up to 1,200 facts.


## [1.0.0-beta.4](https://github.com/nulzo/icelake/tree/v1.0.0-beta.4) - 2026-12-12

### Added

- Opt in to topical chat context with `retrieval.prompt_requires_relevance`. Keep conversational names while excluding unrelated strength-only and link-only memories from both personal and server context.


## [1.0.0-beta.3](https://github.com/nulzo/icelake/tree/v1.0.0-beta.3) - 2026-12-12

### Added

- Filter by expressed interest or active project work with `TopicIntent.INTERESTED` and `TopicIntent.WORKS_ON`. Preserve the original action on shared topics.

### Fixed

- Find low-ranked direct connections and shared topics on busy accounts. Community pages screen out single-person topics before spending the evidence budget. MongoDB adds a compound index on guild and entity slug.


## [1.0.0-beta.2](https://github.com/nulzo/icelake/tree/v1.0.0-beta.2) - 2026-12-12

### Added

- Browse known accounts with `DiscordMemory.community_page`. It returns attributed highlights and a sample of evidence-backed relationships and shared topics for the destination. Custom stores must implement `member_fact_keys` and `get_entities`.

### Fixed

- Rank batched graph reads separately for each requested endpoint so a busy account cannot consume the entire result window. The MongoDB adapter uses the `$topN` accumulator. SQLite uses window functions.


## [1.0.0-beta.1](https://github.com/nulzo/icelake/tree/v1.0.0-beta.1) - 2026-12-12

### Added

- Follow three human reply ancestors, track independent observations through edits and withdrawals, browse audience-checked member profiles, and find shared activities across configured topic spellings. SQLite advances to schema 7. Custom stores need the new support, paging and reverse lookup methods described in MEMORY-V1.md.
- Remember short replies with their original context, show evidence and direction for indirect connections, and distinguish shared tastes from opposing views. Batched consent and entity reads reduce lookups in group conversations. Recall drops memories withdrawn during external ranking.


## [0.7.11](https://github.com/nulzo/icelake/tree/v0.7.11) - 2026-11-06

### Fixed

- Allow eight seconds per retrieval channel and five seconds for optional reranking. Reranking now has an end-to-end deadline, including connection setup and retries.
- Use HTTPX's single connection-setup retry for hosted embeddings and reranking; requests are not replayed after read/write failures.
- Preserve local memories and expose typed degradation warnings when a search or ranking stage fails. Logs include the exception type and deadline.
- During prompt construction, skip vector/reranker stages that already failed in the member lookup when retrieving server context. Later turns retry normally; no shared failure cache or additional storage is introduced.

### Added

- `RecallQuery.use_reranker` allows callers to skip optional reranking for a particular lookup. `RecallWarning.RERANKER_UNAVAILABLE` distinguishes ranking failures from search-channel degradation.
- Regressions cover independent and simultaneous provider failures/timeouts, local memory and name preservation, and recovery on the next turn.

## [0.7.10](https://github.com/nulzo/icelake/tree/v0.7.10) - 2026-11-06

### Fixed

- Learn names from conversational introductions even when extraction combines the introduction with another fact. Reuse the existing self-name span parser and require matching original self-authored evidence, without another model call.
- Cover combined introductions through ingestion, reinforcement, permanent retention and name projection. Live Pi verification also covered nickname preference, full names, withdrawals and subsequent corrections.

## [0.7.9](https://github.com/nulzo/icelake/tree/v0.7.9) - 2026-11-06

### Fixed

- Keep inferred aliases out of ingestion participant labels, preventing stale names from contaminating new memories.
- Recognize natural name withdrawals and introductions embedded in conversation through their extracted, source-grounded facts.
- Honor explicit manual self-name preferences without fabricating Discord citations; retain them as permanent, auditable facts.
- Apply the same naming evidence rules during reconciliation and prompt projection.

### Added

- `access.enabled=False` supports guild-local retrieval without channel authorization or Discord REST calls. Guild isolation, consent, source revision checks and retention still apply. Channel-scoped authorization remains the default for other integrations.
- Audit history distinguishes identity label repairs from factual reinforcement.


## [0.7.8](https://github.com/nulzo/icelake/tree/v0.7.8) - 2026-11-06

### Fixed

- Enforce the distinction between a self-stated full name and an addressing
  preference before semantic reconciliation. A model decision can no longer
  replace one with the other, and unrelated or third-party claims cannot mutate
  sourced name facts. Same-aspect corrections and withdrawals still reconcile.
- Add a regression that forces identical embeddings and an incorrect model
  update: the preferred name survives a subsequent full-name introduction.
  This adds no model calls, database reads or schema changes.

## [0.7.7](https://github.com/nulzo/icelake/tree/v0.7.7) - 2026-11-06

### Fixed

- Recognize name preferences when extraction paraphrases them as a "handle" or
  other wording. The matching direct self-statement supplies naming intent;
  normalization no longer has to contain a specific naming verb. Regression
  tests cover paraphrasing together with omitted/misclassified categories and
  reinforcement, preserving source attribution and audience checks.

## [0.7.6](https://github.com/nulzo/icelake/tree/v0.7.6) - 2026-11-06

### Fixed

- Determine name-preference retention from grounded self-statements even when
  extraction omits or misclassifies the fact category. Names use durable retention
  on insertion and reinforcement; active legacy name records can be extended by
  the existing retention migration. Explicitly temporary nicknames abstain from
  this durable projection. This fixes a failure found with Omni's real model on
  the Raspberry Pi after 0.7.5's deterministic tests passed.

## [0.7.5](https://github.com/nulzo/icelake/tree/v0.7.5) - 2026-11-06

### Added

- Sourced conversational names in `prompt_context`, independent of topic recall,
  and a bounded `name_context` API for names-only turns. Explicit preferences
  outrank self-introductions; changes, withdrawals and Discord-name resets are
  respected without promoting guessed aliases or changing canonical IDs.
- Names inherit fact retention, correction, deletion, consent and fresh audience
  permissions. No new persistence schema or model calls. Existing direct English
  self-introductions can supply names; ambiguous or indirect evidence abstains.

### Fixed

- Short "I go by …" introductions and addressing withdrawals pass the ingest
  noise gate. Extraction explicitly preserves name preferences as personal facts.

## [0.7.4](https://github.com/nulzo/icelake/tree/v0.7.4) - 2026-11-05

### Fixed

- Keep the strongest alias provenance atomically in Mongo, SQLite and the
  reference store. Display-name backfills and inferred aliases cannot downgrade
  verified Discord usernames. Observation now registers supplied usernames.
- Preserve the memory subject's Discord ID and official name in citation support
  checks, separately from the original speaker. Renamed members no longer lose
  that identity context when original passages reach the verifier. Speaker IDs,
  original text, permission revalidation and full-claim support remain required.
- Scoped prompt contexts bind official Discord labels for the asker and referenced
  members while continuing to exclude inferred/private aliases and unbound summaries.

## [0.7.3](https://github.com/nulzo/icelake/tree/v0.7.3) - 2026-11-05

### Fixed

- Authorize role-restricted Discord channels using effective permissions. Prove
  straightforward role policies without scanning members; otherwise check a
  complete fresh REST membership snapshot, bounded to 10,000 members and the
  configured access timeout. Cross-channel disclosure requires source history
  access for every destination reader. Private-thread membership remains required.
- Report access restriction and failure separately from an empty recall result.
  Preserve those warnings in prompt context; strict fact/source reads raise
  `MemoryAccessError` without disclosing denied evidence.

### Changed

- Durable identity, preferences, interests, relationships and experiences no
  longer expire by default. General observations default to 365 days; explicit
  near-term plans keep their short deadlines. Age-based retirement is opt-in
  (`forget_retention_floor=0` by default); recency still affects relevance ranking
  with a 90-day timescale. Corrections, deletion, consent and capacity limits remain.
- `long_term_days` accepts `None` for no expiry. Existing explicit configuration
  remains supported. `retention_extension` plans monotonic updates for active,
  unexpired automatic memories without reviving historical records. Existing
  stored deadlines require an explicit deployment migration.


## [0.7.2](https://github.com/nulzo/icelake/tree/v0.7.2) - 2026-10-23

### Fixed

- Preserve original source excerpts, authors, timestamps and every supporting
  message through retrieval and citation weaving. Mixed citation registries retain
  memory context and revalidate versions, consent and channel access after support
  verification. Unbound summaries no longer enter factual context. Related words
  and vector similarity are retrieval signals, not proof of a statement.

  Source edits and deletions invalidate derived facts and fence stale ingestion.
  Corrections atomically supersede facts with new evidence and retry receipts.
  Merged facts preserve both inputs' provenance; reinforcement retains new sources.

  Mongo lexical search filters before limiting; Mongo and SQLite vectors scan the
  complete requested scope in bounded batches without dropping older candidates.
  Mongo uses NumPy off the event loop. Prompt-budget reservations are transactional
  across processes, and meter snapshots expose operational counters.

  Remove edit-distance rejection of faithful third-person facts. A concise personal
  fact may legitimately closely match its source; extracted first-person statements
  with an unclear subject frame remain rejected.

  Run retention sweeps in a transaction with the existing guild commit fence and a
  durable completion timestamp. Competing workers cannot retire the same version
  twice or discard a concurrent reinforcement; failed sweeps roll back and remain
  eligible for retry. Reference-store retirement now advances versions consistently. ([#discord-memory-reliability](https://github.com/nulzo/icelake/issues/discord-memory-reliability))


## [0.7.0](https://github.com/nulzo/icelake/tree/v0.7.0) - 2026-10-17

### Changed

- Make citation support explicit: exact restatements are cited without provider calls;
  paraphrases require an injected CitationVerifier. Add a bounded structured LLM verifier,
  validate rendered spans and URLs, and remove unsupported claims about citation accuracy.

  Harden SQLite cancellation, mutation transactions, queue ownership and reclaim across
  adapters, consent at extraction/reconciliation boundaries, Mongo bulk generation fences,
  purge/export handling of third-party evidence, and temporal recall. Similarity alone no
  longer reinforces memory; unresolved decisions retain their input in dead letters.

  Bound the full injection estimate, validate embedding responses and URL config values,
  reduce the default embedding cache to 2,048 entries, deduplicate batched embeddings,
  serialize local model calls, and read each graph-pair participant once.

  Migration: remove extraction.near_duplicate_threshold, accept get_summary(..., now=None)
  in custom stores, and acknowledge successful work before release_key(). See README for
  transaction boundaries and remaining production limitations. ([#memory-reliability](https://github.com/nulzo/icelake/issues/memory-reliability))
- Make fact/graph commits and per-message receipts atomic, persist bounded ingest retries, and recover versioned vector projections from a transactional outbox. Mongo mutations now require transactions and PyMongo 4.17+; SQLite uses FULL durability. Add idempotency keys to manual remember commands, audience-aware recall with live Discord authorization, verified operational backup/restore adapters, and annotated conversation replay evaluations. Custom stores/vector adapters must implement the new transaction/outbox/revision contracts. Protected retrieval now requires an audience by default. ([#production-recovery](https://github.com/nulzo/icelake/issues/production-recovery))


## [0.6.1](https://github.com/nulzo/icelake/tree/v0.6.1) - 2026-09-10

### Added

- Two runnable examples covering the rest of the public surface. `examples/citations.py` walks the presentation layer: closed-set registration, provider-anchored web links, `memory.cite` used-only weaving, `weave=False` footers numbered from `Citations.citable`, hashing-embedder paraphrase limits, and `render_fact_list`. `examples/lifecycle.py` covers facts CRUD, identity, events, recall, classify_command, opt-out/purge/export-import, and ops health. ([#citation-lifecycle-examples](https://github.com/nulzo/icelake/issues/citation-lifecycle-examples))
- Entity-centric graph reads and identity collapse. New `graph.users_for_entity(guild, name)` answers "who likes golf?" in one call: stance buckets (positive/negative/other) from typed edges plus mention-only members from incidence links, identity-collapsed. New `graph.shared_n(guild, user_ids)` is the true N-way intersection of members' entity hubs ("what do these three have in common?"), and `shared_attributions` is now the pair form of it. Recall closes the entity loop: `entity_hint` (now also on `prompt_context`) seeds graph-hop from the entity node so "does anyone like golf?" hops golf to members to their hubs. The entity channel matches multi-word aliases longest-first ("board games" resolves as one node). Subject reads (links, pair-intersect, hop) expand to entity twins so members mentioned by name before speaking recall fully. `ScoredFact.hop_path` now records the node path that surfaced each hop fact. Person-entity twins bridge automatically when an alias uniquely registers (`identity.register_alias` / `handle_member_rename`), and un-bridge if the name later becomes ambiguous. `store.link_entity_to_user` accepts `None` to clear. ([#entity-graph-queries](https://github.com/nulzo/icelake/issues/entity-graph-queries))

### Fixed

- Recall no longer raises when the L2 reranker scores fewer documents than the fused pool. Stale vector/graph ids dropped by `get_facts` are skipped; score-arity mismatches and reranker exceptions still degrade to hybrid order. ([#reranker-stale-pool](https://github.com/nulzo/icelake/issues/reranker-stale-pool))


## [0.6.0](https://github.com/nulzo/icelake/tree/v0.6.0) - 2026-09-08

### Added

- Entity-centric graph reads and identity collapse. New `graph.users_for_entity(guild, name)` answers "who likes golf?" in one call — stance buckets (positive/negative/other) from typed edges plus mention-only members from incidence links, identity-collapsed. New `graph.shared_n(guild, user_ids)` is the true N-way intersection of members' entity hubs ("what do these three have in common?"); `shared_attributions` is now the pair form of it. Recall closes the entity loop: `entity_hint` (now also on `prompt_context`) seeds graph-hop from the entity node so "does anyone like golf?" hops golf → members → their hubs; the entity channel matches multi-word aliases longest-first ("board games" resolves as one node); subject reads (links, pair-intersect, hop) expand to entity twins so members mentioned by name before speaking recall fully; `ScoredFact.hop_path` now records the node path that surfaced each hop fact. Person-entity twins bridge automatically when an alias uniquely registers (`identity.register_alias` / `handle_member_rename`), and un-bridge if the name later becomes ambiguous — `store.link_entity_to_user` accepts `None` to clear. ([#entity-graph-queries](https://github.com/nulzo/icelake/issues/entity-graph-queries))


## [0.5.1](https://github.com/nulzo/icelake/tree/v0.5.1) - 2026-09-07

### Removed

- Removed `MeterPurpose.ATTRIBUTION` — attribution no longer performs an LLM call, so there is nothing to meter. ([#attribution-meter](https://github.com/nulzo/icelake/issues/attribution-meter))

### Changed

- Replaced the LLM-based attribution call with deterministic embedder scoring. `DiscordMemory.attribute_citations()` is gone; `DiscordMemory.cite(reply, ctx_or_citations, weave=True)` attributes and weaves in one call — reply segments and source texts are embedded in a single batched call and matched by cosine similarity against `retrieval.citation_min_score` (new, default 0.55), following the ALCE `POSTCITE` pattern. No chat completion, no metered tokens, no parsing of model output; persona paraphrase is absorbed by the same dense embeddings retrieval uses. Added `AttributedReply` (woven `text` plus structured `claims` and used-only `sources`); `icelake.attribute()` now takes an `Embedder` instead of a `ChatLLM`. Migrate: `cited = await memory.cite(reply, ctx)` — `cited.text` replaces `set_.apply(reply, attribution)`. ([#cite-facade](https://github.com/nulzo/icelake/issues/cite-facade))


## [0.5.0](https://github.com/nulzo/icelake/tree/v0.5.0) - 2026-09-07

### Removed

- Removed the tag-echo citation path: `Citations.parse`, `MarkerMode`, `ParsedReply`, `UsedSource`, `Citations.instructions`/`source_list`, `PromptContext.resolve_used`/`apply_citations`, `UsedCitation`, and `render_citation_tag`. The injection block no longer carries `[mem:N]` tags, and no regex parses model output — citation-shaped prose the model writes is inert text, while links only ever come from the closed set via attribution or provider-anchored offsets. Migrate: build the set with `Citations.from_prompt_context(ctx)`, call `await memory.attribute_citations(reply, set_, guild_id=...)`, then `set_.apply(reply, attribution)`. ([#citation-tags](https://github.com/nulzo/icelake/issues/citation-tags))

### Added

- Citations are now grounded **post-generation** via structured attribution, replacing model-echoed tags entirely. The answer model sees plain facts (no `[mem:N]` tags, no URLs, no citation contract); after generation, `DiscordMemory.attribute_citations()` maps verbatim reply spans to the closed citation set in one cheap structured call on the small-model tier, and `Citations.apply(text, attribution)` weaves `[[N]](<url>)` jump links at the verified spans. Only claims a registered source actually supports get cited — retrieved-but-unused sources never render, and source-list dumps are structurally impossible. Added `icelake.attribution` (`attribute`, `ReplyAttribution`, `AttributedClaim`), `Citations.citable`, `fact_source_urls`, and a `MeterPurpose.ATTRIBUTION` meter key. ([#citation-attribution](https://github.com/nulzo/icelake/issues/citation-attribution))


## [0.4.3](https://github.com/nulzo/icelake/tree/v0.4.3) - 2026-09-07

No significant changes.


## [0.4.2](https://github.com/nulzo/icelake/tree/v0.4.2) - 2026-09-07

### Added

- Added `icelake.citations`: a reply-side citation system built on a closed source set with deny-by-default parsing, mirroring how production assistants (ChatGPT, Claude, Perplexity) keep citations reliable. `Citations` seeds from `PromptContext`, registers link sources (`add_source`) and Discord messages (`add_message`) with library-minted `[src:N]` refs, exposes the model-facing `instructions` / `source_list`, and validates with one call — `parse(text, markers=...)` splices provider-anchored offsets, resolves echoed refs, canonicalizes mangled-but-known references, and deletes every citation-shaped token outside the set (invented `[src:9]`, self-written `[1](url)` links, `【…】` artifacts). `parse` returns a structured `ParsedReply` (cleaned `text` + resolved `citations`) so presentation — inline links, footers, or stripped markers — is the consumer's; an `apply(text)` convenience weaves Discord jump links for the common bot path. Also added `MarkerMode`, `CitationSource`, `UsedSource`, `render_fact_list()`, and top-level exports of `Citations`, `MarkerMode`, `ParsedReply`, `UsedSource`, `CitationSource`, `message_url`, and `render_fact_list`. ([#citation-registry](https://github.com/nulzo/icelake/issues/citation-registry))

### Changed

- `PromptContext.apply_citations` now delegates to `Citations.apply` — a single parsing implementation for all citation handling. Behavior tightens deny-by-default: model-written `[N](url)` links whose target is not a registered source and `【…】` artifacts are now removed, while word-attached prose like `array[0]` is preserved. ([#apply-citations-registry](https://github.com/nulzo/icelake/issues/apply-citations-registry))


## [0.4.1](https://github.com/nulzo/icelake/tree/v0.4.1) - 2026-09-07

No significant changes.


## [0.4.0](https://github.com/nulzo/icelake/tree/v0.4.0) - 2026-09-07

### Added

- Closed-ID citation objects plus an optional OpenRouter L2 reranker after RRF.
  The generator may only echo advertised `[mem:N]` tags (or structured `fact_id`
  claims); consumers call `PromptContext.resolve_used` and weave the returned
  objects. Banter emits no IDs, so `used` is empty and no links are inserted.
  Rerank degrades to hybrid order on failure, timeout, or score-arity mismatch.
  `prompt_context` now pair-intersects every combination of mentions and thread
  participants and enables graph-hop recall whenever anyone else is in the turn.
  `graph.shared_attributions` returns both members' stances over shared entities
  so consumers can show agreement and disagreement without a second fetch. ([#citation-objects-reranker](https://github.com/nulzo/icelake/issues/citation-objects-reranker))


## [0.3.4](https://github.com/nulzo/icelake/tree/v0.3.4) - 2026-09-06

### Fixed

- Relation endpoints named after a guild member now collapse to that member's user
  node at write time (no more person-entity twins), and every person-facing graph
  query (`relations_of`, `between`, `shared`, `similar_users`, `entity_stances`,
  `neighbors`) follows `entity.linked_user_id` so pre-existing twins still resolve
  to the member. Reads go through a single seam (`GraphApi._incident`) that unions
  the member's user node with every entity twin and collapses the result, so edges
  stored against a twin (a member mentioned by name before they spoke) surface on
  that member's star. Added `graph.shared(a, b)`: the identity-collapsed,
  weight-ranked intersection of two members' entity edges, with polarity
  preserved. Bot IDs are no longer written to `FactRecord.related_user_ids`. ([#identity-collapse](https://github.com/nulzo/icelake/issues/identity-collapse))


## [0.3.3](https://github.com/nulzo/icelake/tree/v0.3.3) - 2026-08-31

### Added

- Documented the extraction-model benchmark in the README: ranked OpenRouter
  models on the e2e sim (quality, spend, latency) with a fixed weighted score
  so later runs can be appended without rescaling. Includes the 2026-08-30
  challenger round (GPT-4o-mini, GPT-4.1-mini, Gemini 2.5 Flash, Qwen3 32B). ([#model-bench-readme](https://github.com/nulzo/icelake/issues/model-bench-readme))
- Documented the name-in-prose lookup pattern ("what do you know about X?" with no
  @mention): a new README section explains that `prompt_context` is mention-keyed by
  design and shows the resolve-then-strict-fetch flow (`identity.resolve` →
  `facts.list_for_subject`, never guessing on ambiguity) across three entry points —
  slash command (zero LLM), a structured-output router, and native function calling.
  Added `examples/name_lookup_tool.py`, a runnable LLM-free demo of the shared
  handler, and wired the pattern into `examples/omni_style_bot.py` (router +
  `/memory lookup`). ([#name-lookup-docs](https://github.com/nulzo/icelake/issues/name-lookup-docs))
- `RetrievalConfig.top_k` and `RetrievalConfig.max_per_subject` now bound the
  `prompt_context` hot path (previously hardcoded to the `RecallQuery` defaults
  of 8 total / 4 per subject), so consumers can widen per-turn memory injection
  from configuration. ([#prompt-context-caps](https://github.com/nulzo/icelake/issues/prompt-context-caps))

### Changed

- Bench matrix is a per-model OpenRouter param map (reasoning, temperature,
  structured_outputs) instead of one global flag. LlmConfig accepts
  `reasoning=none` to disable thinking on models that allow it. ([#bench-model-params](https://github.com/nulzo/icelake/issues/bench-model-params))


## [0.3.2](https://github.com/nulzo/icelake/tree/v0.3.2) - 2026-08-30

### Added

- Added `lifecycle.decay_stability_days` (default 7.0), the Ebbinghaus timescale:
  retention is now exp(-days / (strength x stability)), so a one-off fact survives
  ~3 weeks instead of ~3 days. Forgetting policy moved into a single pure selector
  (`lifecycle.select_forgotten_facts`) shared by all store adapters — mongo/sqlite
  no longer carry private copies of the decay math, and the sweep is one bulk
  UPDATE instead of per-fact writes. ([#decay-stability](https://github.com/nulzo/icelake/issues/decay-stability))


## [0.3.1](https://github.com/nulzo/icelake/tree/v0.3.1) - 2026-08-29

No significant changes.


## [0.3.0](https://github.com/nulzo/icelake/tree/v0.3.0) - 2026-08-29

No significant changes.


## [0.2.0](https://github.com/nulzo/icelake/tree/v0.2.0) - 2026-08-29

No significant changes.
