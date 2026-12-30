"""DiscordMemory: the consumer facade (API.md Parts 2-3).

Composition root — builds adapters from config, applies port overrides, owns the
worker lifecycle, and exposes the namespaced capability groups. All heavy lifting
lives in focused services; this class only wires and delegates.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from datetime import datetime
from hashlib import sha256
from typing import TypedDict, Unpack

from icelake.adapters.embedders import build_embedder
from icelake.api.classify import CommandClassifier, UserMemoryCommand
from icelake.api.events import EventBus
from icelake.api.facts_api import FactsApi
from icelake.api.groups import AdminApi, GraphApi, IdentityApi
from icelake.attribution import AttributedReply, ReplyAttribution, attribute
from icelake.citations import Citations
from icelake.config import MemoryConfig, StorageBackend
from icelake.consolidation.service import ConsolidationService
from icelake.errors import ConfigError, StorageUnavailableError
from icelake.graph.community import CommunityPage, CommunityReader
from icelake.identity.aliases import strongest_alias
from icelake.identity.guards import BotGuard, ConsentPolicy, SubjectGate
from icelake.ingest.pipeline import SERVER_SUBJECT_KEY, IngestPipeline
from icelake.lifecycle.maintenance import MaintenanceService
from icelake.models.admin import (
    ComponentHealth,
    GuildStats,
    HealthReport,
    HealthStatus,
    MeterSnapshot,
)
from icelake.models.common import Page, TokenUsage
from icelake.models.events import (
    IgnoreReason,
    MessageEvent,
    ObserveReceipt,
    ObserveStatus,
    RejectReason,
)
from icelake.models.facts import AttributionType, FactRecord, SourceRef
from icelake.models.identity import AliasSource
from icelake.models.recovery import RecoveryReport
from icelake.models.retrieval import (
    CHANNELS_DEFAULT,
    CHANNELS_DISCOVERY,
    ChannelName,
    PromptContext,
    RecallQuery,
    RecallResult,
    RecallWarning,
    Resolution,
    Scope,
    ScoredFact,
    discovery_pairs,
)
from icelake.permissions import (
    AccessStatus,
    Audience,
    AudienceGate,
    ChannelAuthorizer,
    MemoryAccessError,
)
from icelake.ports.citations import CitationVerifier
from icelake.ports.clock import Clock, IdGen, SystemClock, UlidIdGen
from icelake.ports.llm import ChatLLM, Embedder, LlmCache, Meter, Reranker
from icelake.ports.queue import IngestQueue, StoredMessage
from icelake.ports.store import MemoryStore
from icelake.ports.vectors import VectorIndex
from icelake.recovery import recover_projections
from icelake.retrieval.injection import InjectionBuilder, estimate_tokens
from icelake.retrieval.service import RecallService

logger = logging.getLogger(__name__)
log = logger

_SERVER_BLOCK_FACTS = 3
_SNIPPET_CHARS = 160
_NAME_FACT_HIT_LIMIT = 10


def _snippet(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= _SNIPPET_CHARS:
        return collapsed
    return collapsed[: _SNIPPET_CHARS - 1] + "…"


def _dropped_observe(
    event: MessageEvent,
    status: ObserveStatus,
    reason: IgnoreReason | RejectReason,
) -> ObserveReceipt:
    """Build a drop receipt and log why observe did not queue the message."""
    logger.debug(
        "observe %s message=%s guild=%s author=%s reason=%s snippet=%r",
        status.value,
        event.message_id,
        event.guild_id,
        event.author_id,
        reason.value,
        _snippet(event.content),
    )
    return ObserveReceipt(message_id=event.message_id, status=status, reason=reason)


class _OpsApi:
    """Worker control plane — the ``memory.ops`` namespace."""

    def __init__(self, client: DiscordMemory) -> None:
        self._client = client

    async def run_pending(self, *, limit_batches: int = 8) -> int:
        """Process due batches now (cron/external-scheduler mode)."""
        await self.recover()
        processed = await self._client._pipeline.run_pending(limit_batches=limit_batches)
        for guild_id in list(self._client.active_guilds):
            if self._client.maintenance.due(guild_id):
                await self._client.maintenance.run_guild(guild_id)
        return processed

    async def recover(self) -> RecoveryReport:
        """Reclaim crashed input leases and retry a bounded set of vector projections."""
        client = self._client
        await client.ensure_started()
        await client._queue.release_expired_leases(client._clock.now())
        return await recover_projections(
            client._store,
            client._vectors,
            client._embedder,
            limit=client.config.recovery.projection_batch_size,
            timeout_seconds=client.config.recovery.projection_timeout_seconds,
            retry_delay_seconds=client.config.recovery.retry_initial_seconds,
        )

    async def backfill_aliases(
        self,
        guild_id: str,
        members: Iterable[tuple[str, str, str]],
    ) -> int:
        """Bulk identity backfill from a member directory.

        ``members`` yields ``(user_id, username, display_name)``. Fixes cold-start
        resolution: users who never spoke since install become resolvable.
        """
        registered = 0
        for user_id, username, display_name in members:
            if username and not username.isdigit():
                await self._client.identity.register_alias(
                    guild_id,
                    user_id,
                    username,
                    source=AliasSource.DISCORD_USERNAME,
                )
                registered += 1
            if display_name and not display_name.isdigit():
                await self._client.identity.register_alias(
                    guild_id,
                    user_id,
                    display_name,
                    source=AliasSource.DISPLAY_NAME,
                )
        return registered

    async def retry_dead_letters(self, guild_id: str | None = None) -> int:
        """Re-drive poison jobs after fixing an underlying failure."""
        await self._client.ensure_started()
        from uuid import uuid4

        guilds = (guild_id,) if guild_id else await self._client._store.list_guild_ids()
        for gid in guilds:
            await self._client._store.set_cursor(gid, "retry_epoch", uuid4().hex)
        return await self._client._queue.requeue_dead_letters(guild_id)

    def meter_snapshot(self) -> MeterSnapshot:
        """Cumulative token/call counters by purpose."""
        return self._client._meter.snapshot()

    async def health(self) -> HealthReport:
        client = self._client
        storage_ok = await client._store.ping()
        components = [
            ComponentHealth(
                component="storage",
                status=HealthStatus.OK if storage_ok else HealthStatus.DOWN,
            ),
            ComponentHealth(
                component="llm",
                status=HealthStatus.OK if client._llm is not None else HealthStatus.DEGRADED,
                detail="" if client._llm is not None else "extraction disabled (no llm)",
            ),
        ]
        from datetime import UTC, datetime

        recovery_pending = await client._store.pending_projections(
            1, now=datetime.max.replace(tzinfo=UTC)
        )
        components.append(
            ComponentHealth(
                component="indexing",
                status=HealthStatus.DEGRADED if recovery_pending else HealthStatus.OK,
                detail="pending projection recovery" if recovery_pending else "",
            )
        )
        pending = 0
        dead = 0
        for guild_id in list(client.active_guilds):
            pending += await client._queue.pending_count(guild_id)
            dead += await client._queue.dead_letter_count(guild_id)
        return HealthReport(
            components=tuple(components),
            pending_messages=pending,
            dead_letters=dead,
        )


class MemoryOverrides(TypedDict, total=False):
    """Optional port injections for ``DiscordMemory(config, **overrides)``.

    Every key is a documented port. Omitting a key builds the adapter from
    config; passing ``None`` for ``llm`` / ``small_llm`` / ``embedder`` /
    ``vectors`` / ``reranker`` explicitly disables that capability (degraded mode).
    """

    clock: Clock
    id_gen: IdGen
    store: MemoryStore
    queue: IngestQueue
    vectors: VectorIndex | None
    embedder: Embedder | None
    reranker: Reranker | None
    channel_authorizer: ChannelAuthorizer
    meter: Meter
    llm: ChatLLM | None
    small_llm: ChatLLM | None


class DiscordMemory:
    """The only class consumers need. See docs/API.md for the full contract."""

    def __init__(self, config: MemoryConfig, **overrides: Unpack[MemoryOverrides]) -> None:
        self.config = config
        self.events = EventBus()
        self._clock: Clock = overrides["clock"] if "clock" in overrides else SystemClock()
        self._id_gen: IdGen = overrides["id_gen"] if "id_gen" in overrides else UlidIdGen()

        self._store: MemoryStore = (
            overrides["store"] if "store" in overrides else _build_store(config)
        )
        backend_queue = getattr(self._store, "queue", None)
        if "queue" in overrides:
            self._queue: IngestQueue = overrides["queue"] or _in_memory_queue()
        else:
            self._queue = backend_queue or _in_memory_queue()

        if "vectors" in overrides:
            self._vectors: VectorIndex | None = overrides["vectors"]
        else:
            self._vectors = getattr(self._store, "vectors", None)

        self._embedder: Embedder | None = (
            overrides["embedder"] if "embedder" in overrides else build_embedder(config.embeddings)
        )
        from icelake.adapters.rerankers import build_reranker

        self._audience_gate = AudienceGate(
            overrides.get("channel_authorizer"),
            timeout_seconds=config.access.timeout_seconds,
            enabled=config.access.enabled,
        )
        self._reranker: Reranker | None = (
            overrides["reranker"]
            if "reranker" in overrides
            else build_reranker(config.retrieval.reranker)
        )

        if "meter" in overrides:
            self._meter: Meter = overrides["meter"]
        else:
            from icelake.adapters.meter import UsageMeter

            self._meter = UsageMeter(config.budgets, self._clock, store=self._store)

        llm_cache: LlmCache | None = None
        if config.llm.cache_responses:
            candidate = getattr(self._store, "llm_cache", None)
            llm_cache = candidate if isinstance(candidate, LlmCache) else None
        self._llm: ChatLLM | None = (
            overrides["llm"]
            if "llm" in overrides
            else _build_llm(config, self._meter, cache=llm_cache)
        )
        if "small_llm" in overrides:
            self._small_llm: ChatLLM | None = overrides["small_llm"]
        elif "llm" not in overrides and config.llm.small_model:
            self._small_llm = _build_llm(
                config, self._meter, model=config.llm.small_model, cache=llm_cache
            )
        else:
            self._small_llm = self._llm

        self._guard = BotGuard()
        consent = ConsentPolicy(self._store)
        self._subject_gate = SubjectGate(self._guard, consent)

        self._pipeline = IngestPipeline(
            config=config,
            clock=self._clock,
            id_gen=self._id_gen,
            queue=self._queue,
            store=self._store,
            vectors=self._vectors,
            embedder=self._embedder,
            llm=self._llm,
            reconcile_llm=self._small_llm,
            verifier_for=lambda guild: self.citation_verifier(guild_id=guild),
            meter=self._meter,
            subject_gate=self._subject_gate,
        )
        self._pipeline.attach_event_bus(self.events)
        self.maintenance = MaintenanceService(
            queue=self._queue,
            store=self._store,
            config=config,
            clock=self._clock,
        )

        async def _group_gate() -> None:
            await self.ensure_started()

        self.facts = FactsApi(
            store=self._store,
            vectors=self._vectors,
            embedder=self._embedder,
            clock=self._clock,
            id_gen=self._id_gen,
            config=config,
            subject_gate=self._subject_gate,
            startup_gate=_group_gate,
            event_bus=self.events,
        )
        self.identity = IdentityApi(self._store, startup_gate=_group_gate)
        self.graph = GraphApi(
            topics=config.retrieval.topics,
            store=self._store,
            startup_gate=_group_gate,
            subject_gate=self._subject_gate,
            audience_gate=self._audience_gate,
            clock=self._clock,
        )
        self.admin = AdminApi(
            self._store, startup_gate=_group_gate, queue=self._queue, vectors=self._vectors
        )
        self.ops = _OpsApi(self)
        self._classifier = CommandClassifier(self._small_llm)
        self._injection = InjectionBuilder()
        self._consolidation = ConsolidationService(
            store=self._store,
            llm=self._small_llm,
            embedder=self._embedder,
            config=config,
            clock=self._clock,
        )
        self._pipeline.attach_consolidation(self._consolidation)

        self.started = False
        self.closing = False
        self._shutdown_done = False
        self._start_lock = asyncio.Lock()
        self.worker_tasks: list[asyncio.Task[None]] = []
        self.active_guilds: set[str] = set()

    # -- lifecycle ---------------------------------------------------------------

    async def ensure_started(self) -> None:
        """Open storage + launch workers on first use (idempotent, lazy).

        Consumers may skip ``start()`` entirely: the first memory call
        initializes the backend automatically (mem0-parity frictionless setup).
        """
        if self.started or self.closing:
            return
        await self.start()

    async def start(self) -> None:
        """Open storage and launch workers (idempotent)."""
        async with self._start_lock:
            if self.started or self._shutdown_done:
                return
            await self._store.setup()
            if self._vectors is not None and self._vectors is not getattr(
                self._store, "vectors", None
            ):
                await self._vectors.setup()
            self.started = True
            # Maintenance must survive restarts: guilds that went quiet still
            # have facts to expire. Derived from stored state, no hot-path cost.
            self.active_guilds.update(await self._store.list_guild_ids())
            from icelake.adapters.embedders import HashingEmbedder

            if isinstance(self._embedder, HashingEmbedder):
                logger.warning(
                    "embeddings=hashing is a deterministic TEST default — recall "
                    "quality is lexical-only. Set embeddings= to a hosted provider "
                    "for production."
                )
            if self.config.workers.enabled:
                for index in range(self.config.workers.count):
                    task = asyncio.create_task(
                        self._worker_loop(),
                        name=f"icelake-worker-{index}",
                    )
                    self.worker_tasks.append(task)

    async def close(self, *, drain: bool = True, timeout_seconds: float = 30.0) -> None:
        """Stop accepting work; drain in-flight batches when ``drain=True``."""
        if not self.started or self.closing:
            return
        self.closing = True
        self._shutdown_done = True
        if self.worker_tasks:
            try:
                # Let in-flight batches finish: the loop exits after its current
                # pass, so their claims complete instead of stranding mid-commit.
                await asyncio.wait_for(
                    asyncio.gather(*self.worker_tasks, return_exceptions=True),
                    timeout_seconds,
                )
            except TimeoutError:
                logger.warning("worker drain timeout; cancelling in-flight batches")
                for task in self.worker_tasks:
                    task.cancel()
                await asyncio.gather(*self.worker_tasks, return_exceptions=True)
        self.worker_tasks.clear()
        if drain:
            try:
                await asyncio.wait_for(
                    self.ops.run_pending(limit_batches=10_000),
                    timeout_seconds,
                )
            except TimeoutError:
                logger.warning("drain timeout exceeded; abandoning in-flight batches")
        closer = getattr(self._reranker, "aclose", None)
        if callable(closer):
            await closer()
        await self._store.close()
        self.started = False

    async def __aenter__(self) -> DiscordMemory:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- ingestion ------------------------------------------------------------------

    async def observe(self, event: MessageEvent) -> ObserveReceipt:
        """Record one message for passive extraction. Never raises operational errors."""
        try:
            await self.ensure_started()
        except Exception:
            log.exception("lazy start failed")
            return _dropped_observe(event, ObserveStatus.REJECTED, RejectReason.STORAGE_UNAVAILABLE)
        try:
            return await self._observe_inner(event)
        except Exception:
            log.warning("observation persistence failed; retry the input", exc_info=True)
            return _dropped_observe(event, ObserveStatus.REJECTED, RejectReason.STORAGE_UNAVAILABLE)

    async def _observe_inner(self, event: MessageEvent) -> ObserveReceipt:
        observe_cfg = self.config.observe

        # 1. Bot guard (structural — never a subject).
        self._guard.note_author(event.author_id, is_bot=event.author_is_bot)
        if event.author_is_bot or self._guard.is_bot(event.author_id):
            return _dropped_observe(event, ObserveStatus.IGNORED, IgnoreReason.BOT_AUTHOR)

        revision = ""
        if event.edited_at is not None:
            from icelake.api.sources import SourceRevision, invalidate_source

            revision = sha256((event.edited_at.isoformat() + event.content).encode()).hexdigest()
            await invalidate_source(
                self._store,
                event.guild_id,
                event.message_id,
                SourceRevision(revision=revision, changed_at=event.edited_at),
            )

        # Supersession must happen even when we cannot learn the replacement.
        if not await self._subject_gate.allows(event.guild_id, event.author_id):
            return _dropped_observe(event, ObserveStatus.IGNORED, IgnoreReason.OPTED_OUT)

        # 3. Content quality gates.
        content = event.content.strip()
        if not content or (
            len(content) < observe_cfg.min_message_chars and not event.reply_to_message_id
        ):
            return _dropped_observe(event, ObserveStatus.IGNORED, IgnoreReason.EMPTY_CONTENT)
        for pattern in observe_cfg.ignore_patterns:
            if re.search(pattern, event.content):
                return _dropped_observe(event, ObserveStatus.IGNORED, IgnoreReason.IGNORED_PATTERN)

        import hashlib

        stored_content = (
            event.content
            if self.config.privacy.store_raw_messages
            else hashlib.sha256(event.content.encode()).hexdigest()[:16]
        )
        participants = (
            event.author_id,
            *(uid for uid in event.mention_ids if uid),
        )
        snapshot = await self._store.governance_generations(
            event.guild_id,
            tuple(dict.fromkeys(participants)),
        )
        message = StoredMessage(
            message_id=f"{event.message_id}@{revision}" if revision else event.message_id,
            source_message_id=event.message_id,
            source_revision=revision,
            source_created_at=event.created_at,
            guild_id=event.guild_id,
            channel_id=event.channel_id,
            author_id=event.author_id,
            subject_key=event.author_id,
            content=stored_content,
            created_at=event.edited_at or event.created_at,
            author_username=event.author_username,
            author_display_name=event.author_display_name,
            author_is_bot=event.author_is_bot,
            mention_ids=event.mention_ids,
            reply_to_message_id=event.reply_to_message_id,
            thread_parent_id=event.thread_parent_id,
            governance=snapshot,
        )
        max_depth = self.config.observe.max_queue_depth_per_guild
        try:
            accepted = await self._queue.put_message(message, max_depth=max_depth)
        except Exception:
            log.exception("observe: queue persistence failed")
            return _dropped_observe(event, ObserveStatus.REJECTED, RejectReason.STORAGE_UNAVAILABLE)
        if not accepted:
            # Distinguish duplicate vs capacity by checking pending count.
            pending = await self._queue.pending_count(event.guild_id)
            if max_depth is not None and pending >= max_depth:
                return _dropped_observe(
                    event, ObserveStatus.REJECTED, RejectReason.QUEUE_OVER_CAPACITY
                )
            return _dropped_observe(event, ObserveStatus.IGNORED, IgnoreReason.DUPLICATE)
        self.active_guilds.add(event.guild_id)
        try:
            await self._register_author_alias(event)
        except Exception:
            log.warning("alias registration failed for %s", event.author_id)
        return ObserveReceipt(message_id=event.message_id, status=ObserveStatus.ACCEPTED)

    async def observe_many(
        self,
        events: tuple[MessageEvent, ...],
    ) -> tuple[ObserveReceipt, ...]:
        """Bulk ingest for history backfill; per-item receipts preserve order."""
        receipts: list[ObserveReceipt] = []
        for event in events:
            receipts.append(await self.observe(event))
        return tuple(receipts)

    async def flush(self, guild_id: str | None = None) -> int:
        """Force-extract every due batch (optionally one guild). Returns processed count."""
        keys = await self._queue.due_batch_keys(
            now=self._clock.now(),
            batch_size=1,
            max_age_seconds=0.0,
            limit=self.config.batching.batch_size_messages * 128,
        )
        processed = 0
        for key in keys:
            if guild_id is not None and key.guild_id != guild_id:
                continue
            report = await self._pipeline.process_key(key)
            if report.summary is not None:
                processed += 1
        return processed

    async def delete_source(
        self,
        guild_id: str,
        message_id: str,
        *,
        deleted_at: datetime | None = None,
    ) -> int:
        """Retire memories citing a deleted message and fence queued observations."""
        from icelake.api.sources import SourceRevision, invalidate_source

        await self.ensure_started()
        return await invalidate_source(
            self._store,
            guild_id,
            message_id,
            SourceRevision(revision="", changed_at=deleted_at or self._clock.now(), deleted=True),
        )

    # -- retrieval ---------------------------------------------------------------

    async def recall(self, query: RecallQuery) -> RecallResult:
        """Explicit retrieval; see :class:`RecallQuery` for the query model."""
        await self.ensure_started()
        if (
            query.audience is None
            and self.config.access.enabled
            and self.config.access.require_audience
        ):
            return RecallResult(warnings=(RecallWarning.AUDIENCE_REQUIRED,))

        async def _reinforce_recalled(fact_ids: list[str]) -> None:
            # mem0-style decay loop (opt-in): recalled facts get their decay
            # clock reset, so frequently-served knowledge floats up over time.
            await self._store.touch_facts(
                query.guild_id,
                tuple(fact_ids),
                accessed_at=self._clock.now(),
            )

        service = RecallService(
            store=self._store,
            vectors=self._vectors,
            embedder=self._embedder,
            reranker=self._reranker,
            config=self.config.retrieval,
            guard=self._guard,
            clock=self._clock,
            stability_days=self.config.lifecycle.decay_stability_days,
            audience_gate=self._audience_gate,
            on_recalled=(
                _reinforce_recalled if self.config.retrieval.reinforce_on_recall else None
            ),
        )
        return await service.recall(query)

    async def name_context(
        self,
        *,
        guild_id: str,
        user_ids: tuple[str, ...],
        audience: Audience | None = None,
        token_budget_tokens: int = 400,
    ) -> PromptContext:
        """Sourced conversational names with fresh permissions and no provider calls.

        Explicit addressing preferences outrank self-stated names. Missing or
        ambiguous evidence yields no name; the caller uses the current Discord label.
        This does not modify aliases or replace canonical Discord IDs.
        """
        from icelake.api.names import build_name_context

        await self.ensure_started()
        if audience is None and self.config.access.enabled and self.config.access.require_audience:
            return PromptContext(injection_block="", warnings=(RecallWarning.AUDIENCE_REQUIRED,))
        return await build_name_context(
            self,
            guild_id=guild_id,
            user_ids=user_ids,
            audience=audience,
            token_budget_tokens=token_budget_tokens,
        )

    async def prompt_context(
        self,
        *,
        guild_id: str,
        asker_id: str,
        text: str | None = None,
        mentioned_ids: tuple[str, ...] = (),
        thread_participant_ids: tuple[str, ...] = (),
        token_budget_tokens: int | None = None,
        entity_hint: str | None = None,
        audience: Audience | None = None,
    ) -> PromptContext:
        """One-call turn context: subjects resolved, facts injected, citations bound.

        This is the frictionless hot path — pass the current message, mention
        ids, and thread participants; get back a paste-ready injection block
        plus citation bindings. Related users (mentions and thread) turn on
        graph-hop recall and pair-intersect every combination so shared
        entities between those people surface without a second call.

        ``entity_hint`` centers the recall on one thing ("golf"): its facts
        rank first and graph-hop expands from the entity node, so answers
        about who cares about the thing arrive with the context.

        With ``retrieval.prompt_requires_relevance``, automatic recall requires a
        lexical, semantic or entity match. Conversational names remain available
        even on turns without a topic. Explicit recall and profile reads are unchanged.
        """
        await self.ensure_started()
        if audience is None and self.config.access.enabled and self.config.access.require_audience:
            return PromptContext(injection_block="", warnings=(RecallWarning.AUDIENCE_REQUIRED,))
        budget = token_budget_tokens or self.config.retrieval.default_token_budget
        subjects, resolutions, warnings_list = await self._resolve_subjects(
            guild_id=guild_id,
            candidates=[asker_id, *mentioned_ids, *thread_participant_ids],
        )
        warnings: list[RecallWarning] = list(warnings_list)
        canonical = {
            resolution.identifier: resolution.resolved.user_id
            for resolution in resolutions
            if resolution.resolved is not None
        }
        asker_id = canonical.get(asker_id, "")
        name_context = await self.name_context(
            guild_id=guild_id,
            user_ids=tuple(subjects),
            audience=audience,
            token_budget_tokens=min(400, budget),
        )
        warnings.extend(name_context.warnings)
        topical = self.config.retrieval.prompt_requires_relevance
        if topical and not ((text or "").strip() or (entity_hint or "").strip()):
            return name_context.model_copy(
                update={
                    "resolutions": tuple(resolutions),
                    "warnings": tuple(dict.fromkeys(warnings)),
                }
            )
        pairs = discovery_pairs(
            asker_id,
            tuple(canonical[uid] for uid in mentioned_ids if uid in canonical),
            tuple(canonical[uid] for uid in thread_participant_ids if uid in canonical),
        )

        result = (
            await self.recall(
                RecallQuery(
                    guild_id=guild_id,
                    audience=audience,
                    text=text,
                    subject_ids=tuple(subjects),
                    scope=Scope.SUBJECTS,
                    pair_ids=pairs,
                    entity_hint=entity_hint,
                    require_relevance=topical,
                    top_k=self.config.retrieval.top_k,
                    max_per_subject=self.config.retrieval.max_per_subject,
                    # Related users make this a relationship-shaped question: hop
                    # facts earn their cost here, so widen to the discovery set.
                    channels=CHANNELS_DISCOVERY if pairs else None,
                )
            )
            if subjects
            else RecallResult(warnings=(RecallWarning.SUBJECT_UNRESOLVED,))
        )
        server_result = await self.recall(
            RecallQuery(
                guild_id=guild_id,
                audience=audience,
                text=text,
                scope=Scope.SERVER,
                require_relevance=topical,
                top_k=_SERVER_BLOCK_FACTS,
                max_per_subject=_SERVER_BLOCK_FACTS,
                # The same query already failed in this turn. Keep local server
                # recall, but do not repeat that provider failure. Later turns
                # try normally; this has no process-wide failure cache.
                channels=(
                    CHANNELS_DEFAULT - {ChannelName.VECTOR}
                    if ChannelName.VECTOR in result.degraded_channels
                    else None
                ),
                use_reranker=RecallWarning.RERANKER_UNAVAILABLE not in result.warnings,
            )
        )
        warnings.extend((*result.warnings, *server_result.warnings))
        if topical and not result.facts and not server_result.facts:
            return name_context.model_copy(
                update={
                    "resolutions": tuple(resolutions),
                    "warnings": tuple(dict.fromkeys(warnings)),
                }
            )

        sections: dict[str, tuple[ScoredFact, ...]] = {}
        summaries: dict[str, str | None] = {}
        alias_notes: dict[str, str] = {}
        display_names: dict[str, str] = {}

        asker_summary_doc = (
            await self._store.get_summary(guild_id, asker_id, now=self._clock.now())
            if audience is None and asker_id and await self._subject_gate.allows(guild_id, asker_id)
            else None
        )
        summaries["asker"] = asker_summary_doc.text if asker_summary_doc else None
        sections["asker"] = tuple(sf for sf in result.facts if sf.fact.subject_id == asker_id)

        other_map: dict[str, list[ScoredFact]] = {}
        for scored in result.facts:
            subject = scored.fact.subject_id
            if subject and subject != asker_id:
                other_map.setdefault(subject, []).append(scored)
        for subject, scored_list in other_map.items():
            if not await self._subject_gate.allows(guild_id, subject):
                continue
            key = f"user:{subject}"
            sections[key] = tuple(scored_list)
            doc = (
                await self._store.get_summary(guild_id, subject, now=self._clock.now())
                if audience is None
                else None
            )
            summaries[key] = doc.text if doc else None
            alias_records = (
                await self._store.aliases_for_user(guild_id, subject) if audience is None else ()
            )
            names = sorted({record.alias_norm for record in alias_records})
            if len(names) > 1:
                alias_notes[key] = (
                    f"Coreference: these names all refer to ONE person: {', '.join(names)}."
                )
            # Header names the SUBJECT. Prefer the strongest alias; fall back to
            # the id. Never use the speaker name stored on the fact.
            best = strongest_alias(alias_records)
            if best:
                display_names[key] = best

        sections["server"] = tuple(sf for sf in server_result.facts if sf.fact.subject_id is None)
        server_doc = (
            await self._store.get_summary(guild_id, None, now=self._clock.now())
            if audience is None and await self._subject_gate.allows(guild_id, None)
            else None
        )
        summaries["server"] = server_doc.text if server_doc else None

        if audience is not None:
            # Official Discord labels are guild-visible identity metadata. Keep
            # inferred/private aliases excluded from scoped context as above.
            for key, values in sections.items():
                if values and (subject := values[0].fact.subject_id):
                    display_names[key] = (
                        await self.identity.display_name(guild_id, subject) or subject
                    )

        for name in name_context.names:
            if name.name is not None:
                key = "asker" if name.user_id == asker_id else f"user:{name.user_id}"
                display_names[key] = name.name

        block, citations, trimmed = self._injection.build(
            asker_id=asker_id,
            facts_by_section=sections,
            summaries=summaries,
            token_budget=budget - name_context.usage.prompt_tokens,
            guild_id=guild_id,
            alias_notes=alias_notes,
            display_names=display_names,
        )
        if trimmed:
            warnings.append(RecallWarning.BUDGET_TRIMMED)
        block = name_context.injection_block + block
        usage_estimate = estimate_tokens(block)
        return PromptContext(
            guild_id=guild_id,
            audience=audience,
            injection_block=block,
            facts=name_context.facts + result.facts + server_result.facts,
            citations=name_context.citations + citations,
            names=name_context.names,
            resolutions=tuple(resolutions),
            asker_summary=summaries["asker"],
            usage=TokenUsage(prompt_tokens=usage_estimate),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def register_bot_id(self, user_id: int | str) -> None:
        """Teach the bot-guard its own id (never a memory subject)."""
        self._guard.register(str(user_id))

    async def cite(
        self,
        text: str,
        source: PromptContext | Citations,
        *,
        weave: bool = True,
        verifier: CitationVerifier | None = None,
    ) -> AttributedReply:
        """Cite exact restatements or explicitly verified paraphrases.

        The default makes no provider calls and abstains on paraphrases. Pass a
        CitationVerifier to check semantic candidates against registered evidence.
        Citation links establish provenance; they do not guarantee source truth.
        ``weave=False`` returns structured spans for your own renderer.
        """
        await self.ensure_started()
        citations = (
            source if isinstance(source, Citations) else Citations.from_prompt_context(source)
        )
        await self._revalidate_citations(citations)
        if not text.strip():
            return AttributedReply(text=text)
        attribution = await attribute(
            text,
            citations,
            self._embedder,
            threshold=self.config.retrieval.citation_min_score,
            verifier=verifier,
        )
        # Verification can await a provider. Recheck after it returns as well.
        await self._revalidate_citations(citations)
        valid = set(citations.sources)
        attribution = ReplyAttribution(
            claims=tuple(
                claim.model_copy(update={"sources": tuple(s for s in claim.sources if s in valid)})
                for claim in attribution.claims
                if any(s in valid for s in claim.sources)
            )
        )
        return AttributedReply(
            text=citations.apply(text, attribution) if weave else text,
            claims=attribution.claims,
            sources=attribution.used,
        )

    async def _revalidate_citations(self, citations: Citations) -> None:
        allowed: set[tuple[int, str]] = set()
        for index, context in enumerate(citations.contexts):
            if context.guild_id is None:
                continue
            current = await self.visible_facts(
                context.guild_id,
                tuple(sf.fact.id for sf in context.facts),
                audience=context.audience,
            )
            versions = {fact.id: fact.version for fact in current}
            allowed.update(
                (index, sf.fact.id)
                for sf in context.facts
                if versions.get(sf.fact.id) == sf.fact.version
            )
        citations.retain_memory(allowed)

    async def community_page(
        self,
        guild_id: str,
        *,
        audience: Audience,
        limit: int = 10,
        cursor: str | None = None,
    ) -> CommunityPage:
        """Browse accounts with firsthand evidence visible at this destination.

        Continue after the last account with next_cursor. Only this page's accounts
        can anchor the sampled graph. A mention alone never establishes membership.
        """
        if not 1 <= limit <= 20:
            raise ValueError("Supply a community page size between 1 and 20")
        if audience is None:
            raise MemoryAccessError(AccessStatus.RESTRICTED)
        await self.ensure_started()

        async def read(ids: tuple[str, ...]) -> tuple[FactRecord, ...]:
            try:
                return await self.visible_facts(guild_id, ids, audience=audience, strict=True)
            except MemoryAccessError as exc:
                if exc.status is AccessStatus.RESTRICTED:
                    return ()
                raise

        reader = CommunityReader(self._store, guild_id, read, self.config.retrieval.topics)
        return await reader.page(limit, cursor)

    async def profile_page(
        self,
        guild_id: str,
        user_id: str,
        *,
        audience: Audience | None,
        limit: int = 20,
        cursor: str | None = None,
        active_only: bool = True,
    ) -> Page[FactRecord]:
        """Browse one member in descending creation-ID order under current permissions.

        A cursor is the last returned fact ID. Reinforcement never reorders a page.
        Recheck the destination on each read and withhold inaccessible cursor IDs.
        """
        if not user_id or not 1 <= limit <= 100:
            raise ValueError("Supply a member and a page size between 1 and 100")
        await self.ensure_started()
        found: list[FactRecord] = []
        restricted = False
        for _ in range(16):
            page = await self._store.list_facts(
                guild_id,
                subject_id=user_id,
                active_only=active_only,
                include_server=False,
                limit=128,
                cursor=cursor,
                newest_first=True,
            )
            records = tuple(f for f in page.items if f.subject_id == user_id)
            try:
                found.extend(
                    await self._visible_records(
                        guild_id, records, audience=audience, active_only=active_only, strict=True
                    )
                )
            except MemoryAccessError as exc:
                if audience is None or exc.status is not AccessStatus.RESTRICTED:
                    raise
                restricted = True
            cursor = page.next_cursor
            if len(found) > limit or not cursor:
                break
        if not found and cursor:
            raise StorageUnavailableError("Profile scan incomplete")
        if not found and restricted:
            raise MemoryAccessError(AccessStatus.RESTRICTED)
        more = len(found) > limit or bool(cursor)
        return Page(items=tuple(found[:limit]), next_cursor=found[:limit][-1].id if more else None)

    async def visible_facts(
        self,
        guild_id: str,
        fact_ids: tuple[str, ...],
        *,
        audience: Audience | None,
        active_only: bool = True,
        strict: bool = False,
    ) -> tuple[FactRecord, ...]:
        """Read current evidence under consent, retention and destination permissions.

        Use this for tool results and graph evidence; raw administration APIs are
        not suitable for public replies. Missing audience fails closed by default.
        With ``strict=True``, access failures raise ``MemoryAccessError`` instead
        of looking like an empty store. No denied evidence is exposed.
        """
        await self.ensure_started()
        records = await self._store.get_facts(guild_id, fact_ids)
        return await self._visible_records(
            guild_id, records, audience=audience, active_only=active_only, strict=strict
        )

    async def _visible_records(
        self,
        guild_id: str,
        records: tuple[FactRecord, ...],
        *,
        audience: Audience | None,
        active_only: bool,
        strict: bool,
    ) -> tuple[FactRecord, ...]:
        if audience is None and self.config.access.enabled and self.config.access.require_audience:
            if strict:
                raise MemoryAccessError(AccessStatus.RESTRICTED)
            return ()
        records = await self._subject_gate.filter_records(guild_id, records)
        if active_only:
            records = tuple(r for r in records if r.is_active and r.is_valid_at(self._clock.now()))
        if audience is not None:
            result = await self._audience_gate.check(guild_id, audience, records)
            if strict and result.status is not AccessStatus.READY:
                raise MemoryAccessError(result.status)
            records = result.facts
        return records

    async def visible_sources(
        self,
        guild_id: str,
        sources: tuple[SourceRef, ...],
        *,
        audience: Audience,
        strict: bool = False,
    ) -> tuple[SourceRef, ...]:
        """Authorize trusted transport message snapshots under consent and current ACLs.

        The caller must read snapshots from its authoritative archive and recheck
        message revisions before publication. Never accept these from model output.
        ``strict=True`` reports access failures as ``MemoryAccessError``.
        """
        await self.ensure_started()
        from icelake.api.sources import source_is_current

        sources = tuple(
            [
                ref
                for ref in sources
                if ref.message_id
                and await source_is_current(self._store, guild_id, ref.message_id, ref.revision)
            ]
        )
        records = tuple(
            FactRecord(
                id=str(index),
                guild_id=guild_id,
                subject_id=ref.author_id,
                text=ref.content_snippet,
                citations=(ref,),
            )
            for index, ref in enumerate(sources)
            if ref.guild_id == guild_id
        )
        records = await self._subject_gate.filter_records(guild_id, records)
        result = await self._audience_gate.check(guild_id, audience, records)
        if strict and result.status is not AccessStatus.READY:
            raise MemoryAccessError(result.status)
        return tuple(record.citations[0] for record in result.facts)

    def citation_verifier(self, *, guild_id: str) -> CitationVerifier | None:
        """Build bounded support verification using the configured, metered LLM."""
        from icelake.adapters.citation_verifier import LlmCitationVerifier

        return LlmCitationVerifier(self._small_llm, guild_id=guild_id) if self._small_llm else None

    # -- misc surface -------------------------------------------------------------

    async def extract_now(self, event: MessageEvent) -> ObserveReceipt:
        """Synchronous add: observe + immediate flush. mem0-parity for tests
        and onboarding flows; production bots should prefer ``observe``."""
        receipt = await self.observe(event)
        if receipt.status is not ObserveStatus.ACCEPTED:
            return receipt
        await self.flush(event.guild_id)
        return receipt

    async def stats(self, guild_id: str) -> GuildStats:
        """Guild memory statistics snapshot."""
        await self.ensure_started()
        return await self._store.guild_stats(guild_id)

    async def classify_command(self, text: str) -> UserMemoryCommand:
        """Detect 'remember X' / 'forget Y' intents. Execution stays consumer-side."""
        return await self._classifier.classify(text)

    async def regenerate_summaries(self, guild_id: str, user_ids: tuple[str, ...] = ()) -> int:
        """Manually refresh profile digests (normally background-scheduled)."""
        count = 0
        targets = user_ids
        if not targets:
            page = await self._store.list_facts(
                guild_id, subject_id="__list__", active_only=False, limit=1
            )
            del page
            rows = await self._store.top_strength_facts(guild_id, subject_ids=None, limit=500)
            targets = tuple({record.subject_id for record in rows if record.subject_id})
        for subject_id in targets:
            summary = await self._consolidation.regenerate_profile(
                guild_id=guild_id,
                subject_id=subject_id,
            )
            if summary is not None:
                count += 1
        server_summary = await self._consolidation.regenerate_profile(
            guild_id=guild_id,
            subject_id=None,
        )
        if server_summary is not None:
            count += 1
        return count

    # -- internals --------------------------------------------------------------

    async def _resolve_subjects(
        self,
        *,
        guild_id: str,
        candidates: list[str],
    ) -> tuple[list[str], list[Resolution], list[RecallWarning]]:
        subjects: list[str] = []
        resolutions: list[Resolution] = []
        warnings: list[RecallWarning] = []
        for identifier in dict.fromkeys(candidates):
            resolution = await self.identity.resolve(guild_id, identifier)
            if resolution.resolved is None and not resolution.ambiguous:
                # Ladder rung 3 (PLAN §3.2): stored name-facts. A single
                # unambiguous self-name match yields a flagged candidate —
                # never auto-attributed without the confidence signal.
                fallback = await self._resolve_via_name_facts(guild_id, identifier)
                if fallback is not None:
                    resolution = fallback
            resolutions.append(resolution)
            if resolution.resolved is None:
                if resolution.ambiguous:
                    warnings.append(RecallWarning.IDENTITY_AMBIGUOUS)
                else:
                    warnings.append(RecallWarning.SUBJECT_UNRESOLVED)
                continue
            subject = resolution.resolved.user_id
            if subject not in subjects and not self._guard.is_bot(subject):
                subjects.append(subject)
        return subjects, resolutions, warnings

    async def _resolve_via_name_facts(
        self,
        guild_id: str,
        identifier: str,
    ) -> Resolution | None:
        """Resolve from stored self-name facts, refusing to decide on a saturated window."""
        import re as _re

        from icelake.models.identity import (
            AliasSource,
            Resolution,
            ResolvedCandidate,
        )

        hits = await self._store.search_facts_text(
            guild_id,
            identifier,
            limit=_NAME_FACT_HIT_LIMIT + 1,
        )
        if not hits:
            return None
        if len(hits) > _NAME_FACT_HIT_LIMIT:
            return Resolution(identifier=identifier, ambiguous=True)
        matched_users: dict[str, float] = {}
        pattern = _re.compile(
            r"\b(my name(?:'s| is)|call me|I go by)\s+"
            + _re.escape(identifier.strip().lower())
            + r"\b",
            _re.IGNORECASE,
        )
        for record, score in hits:
            if record.subject_id is None or record.attribution.type is AttributionType.THIRD_PARTY:
                continue
            if pattern.search(record.text.lower()):
                matched_users.setdefault(
                    record.subject_id,
                    max(score, matched_users.get(record.subject_id, 0)),
                )
        if len(matched_users) != 1:
            if len(matched_users) > 1:
                return Resolution(identifier=identifier, ambiguous=True)
            return None
        user_id = next(iter(matched_users))
        candidate = ResolvedCandidate(
            user_id=user_id,
            matched_alias=identifier.lower(),
            source=AliasSource.REAL_NAME,
            weight=0.6,
            confidence=round(0.6 * matched_users[user_id], 4),
        )
        return Resolution(
            identifier=identifier,
            resolved=candidate,
            candidates=(candidate,),
        )

    async def _register_author_alias(self, event: MessageEvent) -> None:
        if event.author_username and not event.author_username.isdigit():
            await self.identity.register_alias(
                event.guild_id,
                event.author_id,
                event.author_username,
                source=AliasSource.DISCORD_USERNAME,
            )
        display = event.author_display_name or event.author_username
        if display and not display.isdigit():
            await self.identity.handle_member_rename(
                event.guild_id,
                event.author_id,
                display,
            )

    async def _worker_loop(self) -> None:
        poll = self.config.workers.poll_interval_seconds
        heartbeat_every = max(
            1,
            int(self.config.workers.heartbeat_seconds / max(poll, 0.001)),
        )
        ticks = 0
        while not self.closing:
            try:
                await self._queue.release_expired_leases(self._clock.now())
                processed = await self.ops.run_pending(limit_batches=4)
                if processed == 0:
                    await asyncio.sleep(poll)
                ticks += 1
                if ticks % heartbeat_every == 0:
                    for guild_id in list(self.active_guilds):
                        await self._pipeline.flush_subject(
                            guild_id,
                            SERVER_SUBJECT_KEY,
                        )
                        if self.maintenance.due(guild_id):
                            await self.maintenance.run_guild(guild_id)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("worker loop error")
                await asyncio.sleep(poll)


def _in_memory_queue() -> IngestQueue:
    from icelake.adapters.in_memory.queue import InMemoryIngestQueue

    return InMemoryIngestQueue()


def _build_llm(
    config: MemoryConfig,
    meter: Meter,
    *,
    model: str | None = None,
    cache: LlmCache | None = None,
) -> ChatLLM | None:
    if not config.llm.enabled:
        return None
    from icelake.adapters.llm_cache import CachedLLM
    from icelake.adapters.llm_openai_compat import build_chat_llm
    from icelake.adapters.meter import MeteredLLM

    llm_config = config.llm if model is None else config.llm.model_copy(update={"model": model})
    llm: ChatLLM = build_chat_llm(llm_config)
    if cache is not None:
        llm = CachedLLM(llm, cache)
    return MeteredLLM(llm, meter)


def _build_store(config: MemoryConfig) -> MemoryStore:
    backend = config.storage.backend
    if backend is StorageBackend.SQLITE:
        from icelake.adapters.sqlite.store import SqliteStore

        return SqliteStore(config.storage.url)
    if backend is StorageBackend.MONGO:
        from icelake.adapters.mongo import MongoStore

        url = config.storage.url
        database = url.rsplit("/", 1)[-1].split("?")[0] or "icelake"
        if database in {"mongodb", "mongodb+srv"} or not database:
            database = "icelake"
        return MongoStore(url, database=database)
    if backend is StorageBackend.POSTGRES:
        raise ConfigError(
            "postgresql storage is not implemented yet; use sqlite:///... or mongodb://..."
        )
    raise ConfigError(
        f"storage backend {backend!r} requires an adapter package "
        "(e.g. pip install icelake[mongo]) or a store override",
    )


__all__ = ["DiscordMemory", "MemoryOverrides"]
