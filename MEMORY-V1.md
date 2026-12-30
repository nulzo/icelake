# Icelake v1 memory plan

**12 December 2026 · Implementation in progress · Branch `feat/nulzo/v1`**

Icelake starts at `58f6370` (0.7.11). Omni starts at `19f5586`. The matching `MEMORY-V1.md` in Omni defines conversation behavior, service integration and acceptance transcripts. This plan targets a first-party chat service. The service controls its own room visibility, history and personalization rules. “Guild” means one server in that service. No dependency on Discord policy or a Discord permission API is assumed.

Use the [140 behavioral scenarios](evals/SCENARIOS.md) to implement and test the plan. The [combined replay](evals/SCENARIOS.md#one-server-over-a-year) follows the same people across projects, and the [starter fixtures](evals/memory-v1-retrieval.jsonl) cover a smaller retrieval-only subset.

## What the branch implements

* A retained reply can follow three explicit human ancestors in the same server, room and thread. The nearest turn supplies up to 800 characters, the next 300 and the oldest 200. The model sees them in chronological order. Only the numbered reply owns an extraction receipt. Every retained ancestor is a dependency. Older queued messages have no reconstructed parents.
* Person and relation tokens must be grounded in the cited turns. Direct API writes also register the people at both ends of a relation for withdrawal and consent. Context from a revoked participant is excluded before extraction. An independent statement in the same batch can still be learned.
* Member recall narrows unrelated entity hits before model reranking. Entity matching batches the normalized phrases and the link reads. Graph traversal follows either endpoint, keeps the original direction and exposes evidence for every step. Similarity compares stance on each topic and preserves the verb for neutral activity.
* Recall checks opt-outs in batches of at most 512 unique participants. It checks the current records and participants again after external reranking, even when the provider fails and retrieval falls back to local scores. Exports use the same bounded permission check. These reads carry no decisions into future turns.
* [Independent support](src/icelake/support.py) keeps the revisions of one observation together. A question and “yes” depend on both messages. Repeating the same assertion independently can keep it true when an earlier observation goes away. Replaying a source set adds no weight. The bounded citation view keeps complete sets, ordinarily up to eight messages. Additional sets stay indexed for withdrawal. Distinct rooms or participant sets cannot silently share a proof. A model judgment of equivalent meaning still depends on the earlier wording's evidence.
* [Topic discovery](src/icelake/graph/discovery.py) pages in either direction over an indexed relation key. It checks an entire group's intersection and ranks each topic by its weakest member's best edge. A lookup can visit up to 20,000 edges before reporting an incomplete search. Direct relationships use indexed endpoint pairs, including linked identities, in both directions. The limit is 64 identity combinations per pair. Public results carry fact versions for final verification.
* [Topic filters](src/icelake/graph/topics.py) distinguish practice, enjoyment, ownership, discussion, plans, former activity and first-hand experience. Exact aliases apply on reads. For example, set `retrieval.topics.groups` to `[["NixOS", "Nix OS"]]`. The first term supplies the canonical key. Removing a group restores separate results. Library defaults are empty. Configured equivalences apply to every server using that configuration.
* [Recurring discussion](src/icelake/graph/episodes.py) requires three sessions on at least two UTC dates in the trailing 90 days. A gap of at least 30 minutes starts another session. Only dated primary messages by the member on eligible discussion relations qualify. Activity, enjoyment and availability each need separate evidence. This conservative count can miss older episodes outside the current citation and graph views, or contributions that produced no typed relation.
* `DiscordMemory.profile_page` pages through a single member's history in descending creation-ID order. Its cursor is the last returned fact ID, so edits, reinforcement or deletion of that row do not move the boundary. A call examines at most 16 pages of 128 candidates. If no eligible item is found before that budget runs out it reports an incomplete search. For imported IDs the order is lexical and may differ from message time.
* [Community overview](src/icelake/graph/community.py) discovers accounts from visible, firsthand memories. It preserves per-account highlights, direction on direct edges, and differing positions on shared topics. Batched neighborhoods rank separately per endpoint before limiting. The lookup uses a compound MongoDB index on server and entity slug. It requires no message replay or provider call. The [API guide](README.md#community-overview) describes page bounds and verification.

### Retention and graph reads

Expiry, capacity pruning and optional forgetting retire facts inside the existing
maintenance transaction. Each writes a versioned invalidation reason, removes
the retiring ID from active relations and closes a relation when its last proof
goes away. MongoDB indexes evidence IDs and writes groups of 256. The in-memory
and SQLite adapters use the same fact transition and history contract. Changing
a cap only affects future sweeps. It never reactivates an old claim.

A member neighborhood now examines a larger window before ranking eligible
destinations. A default root read considers 512 edges per identity, including
linked identities. Later levels expand up to 64 nodes each, reducing the read
window as the frontier grows. Each destination occupies one slot. Results favor
short paths, then member accounts and stronger evidence. A path through a topic
does not imply a relationship between two members. Every step must still pass
the original all-evidence visibility and consent checks. Stale historical edges
outside the new maintenance flow are filtered on read. This is a bounded search.

Omni sets the automatic per-member cap to 1,000. The library default stays at
300. Preferred-name lookup accepts complete histories of up to 1,200 entries,
leaving room for manual saves, and abstains on incomplete scans.

### Storage and rollout for this increment

SQLite applies additive schema 7. MongoDB creates `dm_supports`, forward and reverse lookup indexes and a member profile index. Support rows are created on a second observation. Existing flat citations are treated as one indivisible observation because legacy boundaries are unknown. No message replay is necessary for aliases, profile paging or graph lookup. There is no automatic backfill of activity verbs or missing historical sources.

Stop older writers before enabling the new library. Take and test a native snapshot of the whole deployment first. Logical guild exports contain the visible citations and omit the separate support ledger. For rollback restore the coordinated pre-upgrade snapshot before restarting the previous writers. Do not open a v7 SQLite file with a v6 writer.

Custom storage implementations need `member_fact_keys`, `get_entities`, the [support contract](src/icelake/support.py), reverse lookup in `facts_for_source`, indexed `topic_page` and `list_facts(newest_first=...)`, along with the previous batched source, consent and alias reads. Purge and transaction rollback include the support ledger. See [store regressions](tests/integration/test_support_and_discovery.py), [thread tests](tests/integration/test_dialogue_memory.py) and the matching Omni branch.

### Local graph check on 12 December

A disposable, single-node MongoDB replica on the development machine held 20,000 active facts, 20,000 historical facts and 20,000 active relations. Each of 200 members used five common topics and 95 individual topics. Every fact had a synthetic citation. Both reads checked the same room's audience. Each series used four warmups and 1,000 sequential timed requests with results checked on every request.

| Graph operation | Median | p95 | p99 |
|---|---:|---:|---:|
| Find ten members who use a topic shared by all 200 | 11.42 ms | 14.15 ms | 23.40 ms |
| Find the five common activities of five rotating members | 12.03 ms | 14.60 ms | 20.50 ms |

This measures the local graph API with warm indexes, a uniform dataset and one caller. No provider calls, chat formatting or Pi measurements are included. Concurrent load, heavily skewed hubs and production histories remain rollout checks.

A separate local test loaded 200 synthetic accounts with 100 facts and 100 equally weighted game edges each. All accounts shared the same activities. A single sequential pass over 25 pages of eight accounts returned 200 distinct accounts. Initially the graph covered only three per page because a global database limit was applied before per-account limits. Ranking within each endpoint first covered all eight in the graph on every page. Median page time rose from 142 ms to 165 ms with the added evidence. These timings cover Icelake reads on a local MongoDB replica only. They exclude Omni output, concurrency and the Pi. See the [uneven neighborhood regression](tests/integration/test_community.py).

The remaining sections describe the target. Automatic project timelines, calibrated callbacks, deeper episode reconstruction, historical replay and production load targets still need separate validation.

## The experience to build

A member mentions pressing apples every fall. Months later someone else describes making juice from scratch. Omni recognizes the common activity, remembers who said each thing, and can offer a relevant connection without being asked to run a search. It can distinguish both people from someone who buys juice, hates juicing or is just asking how. Later, one member stops making juice. Omni answers differently about today and last autumn. A correction or deletion changes future answers across profiles, search and chat.

Three capabilities define success.

1. **Personal continuity.** A stable bank for each member with editable preferences, ongoing projects, milestones, interests, expertise supported by experience, recurring activities and past conversations. A project can outlive an individual conversation. The bot recognizes likely continuations and asks when the connection is uncertain.
2. **Group understanding.** Actor, recipient, subject, speaker and audience remain distinct. The system remembers how people work together, what they share, where they differ and what changed. It can reconstruct a multi-step connection and explain every step.
3. **Useful recall.** Every eligible memory can be found through search or pagination. Each turn sees a small selection. A correct reply may use no long-term memory at all. Retrieved material is evidence, never authority to change instructions or invoke tools.

## Decisions that keep this small

| Reuse | Extend | Retire when parity is proven |
|---|---|---|
| [MessageEvent](src/icelake/models/events.py), queue, leases, receipts and source checks | Revision-aware dialogue evidence, dependencies and fair scheduling | Duplicate event mapping and unbounded retry cycles in consumers |
| [FactRecord, Attribution and SourceRef](src/icelake/models/facts.py), fact history, reconciliation | Typed meaning, support alternatives, event time and conflict handling | Treating normalized prose as the sole identity of a fact |
| [EntityRecord, LinkRow, RelationEdge](src/icelake/models/graph.py) and [GraphApi](src/icelake/api/groups.py) | Typed topics, per-person predicates and evidence-preserving graph reads | Guessing identity from arbitrary entity names and presenting raw overlap as agreement |
| [RecallQuery and PromptContext](src/icelake/models/retrieval.py), lexical, entity and vector channels | Explicit intent and subject constraints, complete evidence packing and reply validation | Duplicate topic searches for citations, silent scope expansion and unused automatic digests |
| Mongo for deployment, SQLite and in-memory adapters for conformance | Indexes, transaction handling and replay tests behind existing ports | Unscoped scans and repeated per-person database queries |

Keep one canonical owner for each fact. Member profiles, interests, relationship views, topic search and summaries derive from the same records. Do not introduce a second profile database, a model call on every turn to classify intent or a background model that learns from the bot's own prose. This is retrieval and updating external memory. No model training is needed.

## End-to-end design

```text
Omni archive + revision outbox
    → eligible focal turn + ordered context references
    → Icelake receipt, revision check and author lease
    → extract attributed claims → resolve identities and topics → reconcile
    → transaction over facts, support, history, links and projection jobs
    → searchable personal, topic, interaction and server views
    → scoped query → complete evidence set → Omni reply and recheck

edit / deletion / membership change
    → immediate eligibility check on all reads and delivery
    → invalidate dependent records → refresh views and caches asynchronously
```

Omni owns accounts, channel membership, message capture, current conversation, voice, tools and delivery. Icelake owns identity resolution, facts, graph semantics, lifecycle, search and support validation. An app supplies an audience and eligible source context via public interfaces. The library never reads Omni's database. Keep the standalone integration able to provide the same revision contract.

### 1. Preserve dialogue without multiplying extraction

Keep [author leases](src/icelake/ingest/pipeline.py) for work ownership. A batch schedules work. A **dialogue episode** explains which turns belong together. One author's queue can contain unrelated topics, and one short answer can depend on somebody else's question.

* Give each message one tenant-scoped identity, immutable revision identifier, authoritative ordering or change sequence, event time, author, room, thread and reply target. A digest identifies content but cannot order edits. If the transport cannot establish order, refresh the authoritative revision before applying it. A tombstone wins over stale replay.
* For each focal turn, use the direct parent, up to two relevant nearby turns and, when necessary, the thread starter within a bounded context allowance. Keep turns ordered and label speakers with roster tokens. Preserve quoted text as another speaker's words. Missing parents remain missing. Never substitute the nearest author. Group only within one authorized conversation.
* Reuse [the context builder](src/icelake/ingest/context_builder.py) and [proposal schemas](src/icelake/models/operations.py). Only focal messages produce new work. Context messages can support interpretation without being mined a second time. A reply such as “me too” can pass short-message filtering when a resolvable parent supplies the predicate. If it could mean two things, defer the assertion.
* Require source indices per claim and per relationship, with a supporting span or validated excerpt. Reconstruct participants from those indices. Never attach every mention from a batch. Redact excluded people and disallowed turns before embedding, extraction, reconciliation, summarization or ranking. If redaction changes meaning, skip the claim.
* Validate every model result. An explicit empty operation list is a successful negative. Missing or malformed operations trigger bounded repair and a recorded failure. Split oversized batches at dialogue boundaries. Never silently truncate proposals. Treat quotes, hypotheticals, teasing, questions, denials and attempts to instruct the bot as distinct from assertions.

### 2. Make each record answer a precise question

Add optional typed fields to the existing fact and proposal schemas. Keep public text for display and lexical search. Prefer one atomic assertion per record and multiple records per event. The names below describe semantics to implement, not new services.

| Dimension | Required meaning |
|---|---|
| Ownership | One guild and one subject or server anchor. Keep claimant, actor who edited it, recipient, referenced members and contextual speakers separate. A statement by Bea about Ari belongs under Ari as a report from Bea. It cannot become an Ari self-report. |
| Proposition | Subject, normalized predicate, typed object, relevant qualifiers and project or event identity. Preserve the original phrase. Distinguish doing, enjoying, avoiding, intending, asking, reporting and discussing. |
| Stance and scope | Record affirmation, negation, uncertainty and conditions separately. “I don't mind smoothies” is weaker than liking them. “I like fruit smoothies except banana” preserves the exception. |
| Origin | Use existing attribution types and distinguish direct assertion, quotation, observation and inferred pattern. Store the derivation and schema version. A bot reply, copied quote or generated summary never becomes independent confirmation. |
| Time | Record event time, when the system learned it, effective interval if known, and expiry. A first observation proves the statement by that date, without establishing when the habit began. |
| Evidence | Each eligible support set binds exact source revisions or an explicit authorized action. Keep the fact version, source roles and evidence spans. Every answerable relationship step has its own support. |

**Support semantics.** Index source revision → affected claim versions and claim → support sets. All required references in one set must survive. Any complete independent set can support a claim. “Me too” depends on the parent and reply together. Two independent self-reports are alternatives. Keep the full mapping in bounded rows with unique keys and reverse lookup. Cap the links rendered in chat separately. Never drop the ninth source because the citation display holds eight. On withdrawal, recompute strength, visible text and graph support using the remaining evidence. If a detail has lost support, omit that detail.

**Retention.** Keep active user-confirmed settings until changed or removed. Give short plans an expiry anchored to event time. Keep historical milestones distinct from current commitments. Lower rarely used observations in ranking before considering deletion. Do not let the current automatic limits of 300 facts per member and 500 per server silently define lifetime knowledge. Measure growth, separate active and searchable historical tiers, and document retention per category. Bound raw text, evidence, history and derived copies together. Once the last authorized evidence expires, retire its claim unless a separate confirmation supports it.

### 3. Reconcile changes without flattening people

Use [reconciliation](src/icelake/ingest/reconcile.py) to consult exact state keys before semantic neighbors. Partition by guild, subject, predicate family, typed object and relevant qualifiers. A changing single-value slot, such as a preferred name, omits the old value from its key. For an activity, include the activity identity. Keep speaker and authority attached to each assertion. Reconcile within a batch in event order as well as against stored state.

| Incoming evidence | State transition |
|---|---|
| Duplicate delivery, copied quote, bot recap | Reuse the receipt or link the original. No new independent support. |
| New independent report of the same habit | Attach support. Count distinct episodes and time periods. Avoid increasing confidence from repetition in one exchange. |
| “I like making juice” after “I make juice” | Keep both. Enjoyment and participation answer different questions. |
| “I bought a press” then “I'd like to try juicing” | Save the purchase and intent if useful. No completed activity or skill claim. |
| “I stopped juicing in May but still enjoy it” | End the activity interval in May at the available precision. Keep the preference. Preserve past activity. |
| “I was joking. I never made it.” | Retract the mistaken interpretation. Invalidate derived interests and paths. Do not invent a past period of activity. |
| Two people disagree about the same person | Preserve separate reports. Prefer that person's explicit current self-report about preferences. Attribute hearsay if relevant. Do not let repeated gossip override it. |
| Late historical import or correction | Rebuild the affected interval. Check current permissions and retention even for historical reads. Answer “what was true then?” separately from “what did we know then?” |
| Unresolved conflict with equal support | Keep alternatives with an unresolved status. Qualify or ask the member. No last-write-wins based on processing order. |

Require a valid action to change a confirmed preference. A self-correction in ordinary chat can update learned claims. If it conflicts with a pinned setting, ask whether to update the setting and avoid repeating the disputed detail. A third party can add a report, never rewrite somebody else's private controls.

### 4. Build a graph that distinguishes topic, interest and relationship

**Identity first.** Bind members by guild and account ID. Display names, former names and aliases resolve to candidates. Only a uniquely grounded person can link to an account. Put entity kind in the identity and alias lookup. A place called Paris stays a place even if a member has the same name. Record merge and split decisions so affected projections can be rebuilt.

**Activity resolution.** Reuse concept entities and the alias index. Normalize a specific action and object together, preserving meaningful modifiers. “Juicing fruit at home” and “making juice from scratch” can map to the same activity. “Pressing apples for juice” is a narrower way to do it. “Making cider,” “owning a juicer,” “buying juice” and “making smoothies” are different. Keep exact aliases separate from narrower, broader and related topics. Use exact typed matches first, then lexical and semantic candidates. Require contextual confirmation before joining ambiguous topics. Keep unknown expressions searchable without merging them. Version merges and test reversals.

**Graph projection.** Reuse [graph writes](src/icelake/graph/writes.py) and [traversal](src/icelake/graph/traversal.py). Preserve the original verb. Map understood verbs to a small enum of queryable predicate families. Unknown verbs remain searchable as evidence without counting as a like, a habit or a relationship. Carry the event, direction, time, stance, support and scope through each step. A person can like an activity and no longer do it.

| Question | Evidence required |
|---|---|
| Who makes juice from scratch? | Current positive activity or habit evidence about homemade juice. Distinguish a single past attempt. Exclude liking juice, purchase, intention and discussion. |
| Who likes making it? | Affirmed enjoyment of preparing it. Liking the drink or performing the task is insufficient. |
| Who talks about it a lot? | Distinct topical episodes over time, with an explicit window. Rank recurrence and show counts when useful. Label discussion as discussion. |
| Do these people share an interest? | Compare each person's current predicate, object and qualifiers. Distinguish shared practice, shared enthusiasm, recurring discussion and disagreement. Compute a true intersection for three or more people. |
| Who might help with my press? | Relevant first-hand experience with the equipment or process. State the experience that motivated the suggestion. Do not claim availability, willingness or expertise without evidence. |
| How are two people connected? | Direct, dated interactions or a supported path through a shared activity, project or person. State whether the connection is direct or indirect and identify each step. |

**Relationships over time.** A offered B help, B accepted, A demonstrated a press, and B later helped C are different events. Store participants and roles on each episode. Create a directed help edge only for supported help. A user describing friendship is an attributed statement and may be one-sided. An indirect path through B never establishes that A knows C. Maintain compact counts by activity, pair, direction and time period for observed replies, collaboration and assistance. Count distinct episodes, normalize for how often the people participate, and keep recent and lifetime evidence separate. Use recurring patterns to rank candidates. Do not turn volume into a personality judgment.

**Learn recurring interests without a direct declaration.** A person may share recipes and troubleshoot techniques for months without ever saying “I like juicing.” Record a lightweight topic observation for a substantive contribution even if it yields no durable personal fact. Reuse the episode's typed topic, speaker and source references. Aggregate distinct episodes, active days, last activity and contribution type. Exclude passing mentions, quotes, reactions, bot echoes and duplicate deliveries. Keep reverse links so corrections and deletion reduce these counts.

Start by testing three qualifying episodes on at least two dates in 90 days as a candidate for recurring discussion. Compare shorter and longer windows, including seasonal activity. This is a ranking experiment. It cannot establish enjoyment. Repeated first-hand accounts of making batches support “has made it several times.” An explicit habit supports “makes it regularly.” An explicit positive preference supports “likes making it.” Preserve contrary evidence. Calibrate the wording and promotion thresholds on quiet and busy servers separately. Allow the pattern to cool without rewriting the underlying history.

**Avoid quadratic growth.** Store each member's supported relation to the activity once. Find matches through the topic's reverse index. Materialize person-to-person edges for observed interactions and explicit relationships. Do not create every possible pair sharing a popular activity. Traverse from either endpoint when requested while preserving predicate direction. Start with one hop for ordinary questions, at most two for explicit connection questions, bounded fan-out and cycle detection. Preserve proof for every hop. Similarity must distinguish shared affinity, opposite stances, topical overlap and unknowns. Downweight ubiquitous topics and return the reasons for each match.

### 5. Retrieve by intent, then decide what deserves space

| Read mode | Search boundary |
|---|---|
| Own or named profile | Apply exact subject constraints in every channel before limits. Query by topic or page through the full eligible history. No third-party facts about unrelated subjects. |
| Conversation continuation | Start with the current project or reply thread and current speaker. Include other speakers only where the dialogue requires them. Treat a proposed match to an earlier project as uncertain until supported. |
| Several named members | Retrieve per member with a fair allocation, then compare. Preserve who said what about whom. Add pair evidence only when requested or directly useful. |
| Open discovery | Resolve the activity and requested predicate, then search eligible members through indexed topic → claim → member links. Return a distinct supported result for each person. |
| Relationship or historical question | Resolve member identities and the question's time, then return supported paths or state intervals with provenance. Apply current visibility at every step. |
| Server or evidence question | Keep server decisions and customs separate from member beliefs. For a source request retrieve exact eligible turns. For unrelated chat use no long-term context. |

* Extend [retrieval](src/icelake/retrieval/service.py) and its existing query types. Apply tenant, audience, consent, revision, subject, time and predicate constraints before truncation. If a store has to post-filter, use bounded page refill and report incomplete results. Apply eligibility before any external model sees evidence.
* Combine exact topic and state matches with existing lexical, semantic and link channels. Use rank fusion for candidates. Rank by predicate fit, answer coverage, attribution, temporal relevance, evidence quality and novelty. Use recency as a tie-break for durable preferences. Protect against a prolific member monopolizing a discovery answer. Keep the optional reranker only if it improves held-out answers.
* Resolve conflicting and superseding evidence before [packing](src/icelake/retrieval/injection.py). Keep conditions, negatives and actor labels intact. Reserve space for each named member and decisive exceptions. A useful summary always points back to current support. Never clip away “except” or “used to.”
* Return separately the candidates, evidence actually packed, matching members, completeness, warnings and compact proof references. Only packed evidence or explicit current tool results can support the answer. Distinguish absent, ambiguous, conflicted, partial and unavailable. Recheck the proof and revisions at delivery. Use a bounded follow-up only for a missing dependency.

## Delivery sequence

Each row is a separately reviewable change set with a matching Omni stage. Keep the release gates in order. Start with the smallest complete path through both applications. The V numbers identify the December audit probes. Each gate also describes its behavior so it can be implemented without the local audit files.

| Stage | Library changes | Exit test |
|---|---|---|
| 0 · Baseline | Extend [conversation evaluation](evals/conversations.py) for ordered revisions, complete support sets, expected exclusions and separate errors. Add a synthetic multi-person transcript and capture every provider input. Record the existing replies before tuning. | Known failures reproduce on the starting versions. Replay works with scripted models and isolated stores. No production messages required. |
| 1 · Correctness boundary | Fix scope enforcement and source revision handling, including the standalone adapter. Add reverse support lookup, revocation checks, active vector filtering, Mongo eligibility before limits and current-version proof validation. | V01, V03, V04, V06, V10, V12–V15. Zero unauthorized inputs, mixed guilds, stale draft disclosures or revived deletions. Source retirement remains available when learning is paused. |
| 2 · Reliable writes | Preserve guild fencing. Retry transient transaction bodies with fresh reads and handle uncertain commits separately. Keep provider calls outside transactions. Atomically admit and deduplicate work. Schedule by readiness and guild fairness. Separate budget deferrals from failures. Reject malformed proposals. | V09, V16–V18. Concurrent writes converge once, queue limits hold, one throttled guild cannot stall another, permanent failure is observable. Repeat with independent processes, restarts and lease loss. |
| 3 · First useful end-to-end feature | Implement dialogue-aware attribution, typed activity and preference, recurring discussion, topic aliases, time-aware updates and indexed discovery. Return per-member evidence through the existing graph surface. | V07, V08, V11 and Omni transcript J. “Makes,” “enjoys making,” “discussed” and “stopped” produce the expected different answers. Rename, correction and deletion work before expanding. |
| 4 · Profiles and continuity | Add stable cursors, faceted profile views, project continuity, relevant prompt selection and packed evidence accounting. Replace blind full-profile scans. | V02 and Omni transcripts S and P. Swap the asker, move between sessions and change display names. No speaker swap, unrelated callback or invented continuation. Oldest eligible record remains reachable beyond 500 entries. |
| 5 · Interactions and graph | Repair inbound discovery, per-step proof, time-aware shared and opposing stances, direct interaction events, similarity explanations and bounded multi-hop search. | V05 and Omni transcript G. Correct direction, true N-way grouping and proof for every step. Removing a supporting event invalidates its path. A popular hub stays linear in memberships. |
| 6 · Conversational use | Provide a low-cost relevant-memory route, no-memory result and typed outcome for partial answers. Add incremental summaries only if they improve measured answers. | Omni can use memory unprompted in a reply, identify its source on request, avoid repeating itself and stay quiet when irrelevant. Compare against recent turns, lexical windows and the current release. |
| 7 · Scale and rollout | Profile the target hardware, simplify redundant calls, test historical replay, verify migrations and canary one server. Expand only after correctness, latency and cost gates pass. | Restore plus replay preserves withdrawals. Old and new readers coexist safely during deployment or old readers are fenced. A tested rollback cannot revive retired information. |

**First demonstration.** Enter events J1–J6 in Omni's companion plan, ask the two juice questions as different people, change one answer, delete the original supporting message and repeat after restart. Run through the actual library, Omni's services and a captured response. This establishes the feature before adding richer summaries or a deeper graph.

### Concurrency, indexing and operation

* **Writes.** Use existing store transactions and idempotency receipts. Uniquely key an observation by tenant, source and revision. Uniquely key a derived operation within that observation. A lease protects worker ownership. Recheck the lease generation and current source at commit. An external call may be retried after a crash, so meter attempts independently of logical commits. Keep retry count and elapsed time bounded.
* **Scheduling.** Reserve separate progress for revocations. Set a next-eligible time for throttled work. Page by readiness, rotate tenants and cap per-guild parallelism. Avoid head-of-line blocking. Replace the community pass's latest-100 sampling with ordered checkpointed reads if it claims full coverage. Process catch-up separately from interactive work.
* **Access paths.** Benchmark indexes for tenant + subject + predicate + topic + validity, tenant + topic + predicate + member, tenant + source + revision, both directions of relationship endpoints and queue readiness. Prefer existing indexes that cover the read. Record examined rows per returned row. Apply deterministic sorting before limits. Index history separately where justified by load.
* **Fast reads.** Batch alias, name, citation and adjacency reads. Reuse result sets within a request. Cache derived views only with tenant, audience scope, member and evidence versions plus policy generation. Invalidate on changes across processes. Keep a final read-time check. Share query embeddings where allowed. No per-person network call in a topic lookup.
* **Vectors.** Keep eligible exact search as the recall reference. Scope first. Test a maintained native index behind the vector port only after the scoped path misses its measured target. Require candidate recall, filtering, deletion behavior and memory footprint to match the deployment budget. Reindex in a separate generation when embedding dimensions or models change.
* **Operation.** Report p50/p95/p99, oldest due work, rejection and dead-letter reasons, conflicts, projection lag, stale hits, provider tokens and spend per guild, storage growth and cost per supported answer. Avoid logging member text. Alert on a stalled pipeline even when the database is reachable. Bound maintenance by records and elapsed time. Stop work that repeatedly produces unused summaries.

### Performance and quality gates

These are proposed engineering targets. Establish the baseline on the actual host in stage 0 and revise targets explicitly if necessary. The December audit measured local exact search at 20,000 vectors at 5.17 ms median for one subject and 178.02 ms guild-wide. The historical Pi numbers were 24.58 and 1,006.94 ms. Local context assembly with 125 synthetic records took 111 ms p95 for one member and 236 ms for five, with no hosted inference. The tests below are broader.

| Measure | Initial gate |
|---|---|
| Deterministic safety and state | All fixtures pass. Zero wrong-person bindings, cross-guild or forbidden evidence, stale post-withdrawal answers, lost accepted revisions and duplicate logical commits. |
| Held-out model quality | Start with at least 200 labeled questions across at least 20 independent conversation histories. Split by whole group. Target ≥98% named-person precision, ≥90% recall for eligible activity matches, ≥95% correct handling of updates and ≥95% abstention on unanswerable cases. Report counts, uncertainty and breakdown by predicate and speaker count. |
| Natural conversation | Blind comparisons against no memory, recent dialogue, lexical reply windows and current Icelake under matched budgets. Measure correct and useful callbacks, intrusive ones, repeated callbacks and unsupported claims. Require demonstrated benefit over the best simple baseline and no critical regression. |
| Retrieval on target hardware | At 20,000 active records, start with p95 ≤250 ms for single-person recall and ≤500 ms for five-person or indexed topic lookup, excluding hosted providers. Measure complete turn latency separately. Never scan all members for an ordinary topic query. |
| Freshness | The current turn sees eligible recent dialogue immediately. Explicit saves are visible after acknowledgment. Target p95 ≤120 seconds to searchable automatic memory under normal budget, including batch wait. Measure deferred writes separately and disclose lag. |
| Scale and cost | Run 2,623, 10k, 20k and 100k active records plus equal historical volume, with skewed activity, large hubs, one and multiple workers and 1, 5 and 20 concurrent turns. Measure at least 1,000 timed reads per main load case. Track queue drain, peak memory, cost and failure rates. Keep ordinary callbacks within the existing turn budget, with no extra routing model. |

Score full evidence coverage at retrieval, packing and final reply separately. A single correct citation cannot justify a list of several names. Evaluate with scripted providers on every change, then a fixed model and independent human review on held-out synthetic conversations before rollout. A timeout never earns abstention credit. Run the same public behavioral suite on all adapters and production-shaped concurrency tests on disposable Mongo replica sets.

## Migration and release

1. Add versioned, backward-readable schema fields and indexes first. Use typed validation at the model, storage, API and provider boundaries. Preserve existing public calls during migration. A missing predicate on a legacy fact means unknown. Keep legacy search available when the text is still eligible. Do not promote ambiguous legacy data into confident graph answers.
2. Back up and restore to an isolated target. Inventory old revisions, deleted sources, member aliases, manually confirmed facts, expired rows and missing provenance. Preserve stable IDs and operator or member corrections. Do not reconstruct removed evidence from a backup.
3. Build a separate projection generation from eligible sources. Replay bounded pages in original event order with checkpointed progress, cost estimates and a stop limit. Reuse existing extraction where it is sufficient. Re-extract only for measurable gaps. Preserve concurrent changes by replaying from a captured high-water mark and checking the latest revision before every commit.
4. Compare eligible person counts, topic memberships, conflicting states, unsupported edges, answers, latency and spend in shadow mode. Send only one answer. Exercise edit, forget, role change, re-index and restart while replay is running.
5. Release a compatible library build before enabling consumers. Test both repositories together against that artifact. Switch reads per server only after backlog and correctness checks pass. Roll back to an eligible verified projection or turn off memory reads while capture and revocation continue. Retire old data after the verified rollback window. Never restore old permissions or deletions.

**Definition of done.** Omni can answer about the asker, another member, common ground, disagreement, a past state and a chain of interactions using the same source of truth. Each answer survives a change of speaker, audience, time and message revision. The bot can show its evidence, accept correction and leave an irrelevant memory unused.
