"""Recall orchestration: channels → RRF → hybrid rerank → hard filters (§5)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from typing import Any

from icelake.config import RetrievalConfig
from icelake.governance import fact_participants
from icelake.identity.guards import BotGuard, ConsentPolicy, SubjectGate
from icelake.lifecycle.strength import retention, strength_signal
from icelake.models.facts import FactRecord
from icelake.models.retrieval import (
    CHANNELS_DEFAULT,
    ChannelName,
    ChannelSet,
    RecallQuery,
    RecallResult,
    RecallWarning,
    Scope,
    ScoreComponents,
    ScoredFact,
)
from icelake.permissions import AccessStatus, AudienceGate
from icelake.ports.clock import Clock
from icelake.ports.llm import Embedder, Reranker
from icelake.ports.store import MemoryStore, NodeRef
from icelake.ports.vectors import VectorIndex
from icelake.retrieval import channels as ch
from icelake.scoring.fusion import (
    RankedChannel,
    RerankInputs,
    RerankResult,
    hybrid_rerank,
    reciprocal_rank_fusion,
)

logger = logging.getLogger(__name__)


class RecallService:
    """Read-path orchestrator. Zero LLM calls by design; never raises."""

    def __init__(
        self,
        *,
        store: MemoryStore,
        vectors: VectorIndex | None,
        embedder: Embedder | None,
        reranker: Reranker | None = None,
        config: RetrievalConfig,
        guard: BotGuard | None = None,
        is_subject_blocked: Callable[[str, str], Awaitable[bool]] | None = None,
        on_recalled: Any = None,
        clock: Clock | None = None,
        stability_days: float = 1.0,
        audience_gate: AudienceGate | None = None,
    ) -> None:
        self._audience_gate = audience_gate or AudienceGate()
        self._store = store
        self._vectors = vectors
        self._embedder = embedder
        self._reranker = reranker
        self._config = config
        self._subjects = SubjectGate(guard or BotGuard(), ConsentPolicy(store))
        self._is_subject_blocked = is_subject_blocked
        self._on_recalled = on_recalled
        self._clock = clock
        # Must match the maintenance sweep's decay timescale — ranking and
        # forgetting are two views of the same curve.
        self._stability_days = stability_days

    async def recall(self, query: RecallQuery) -> RecallResult:
        """Retrieve eligible memories, keeping explicit guild and entity discovery available."""
        if (
            query.scope is Scope.SUBJECTS
            and not query.subject_ids
            and not query.pair_ids
            and not query.entity_hint
        ):
            return RecallResult(warnings=(RecallWarning.SUBJECT_UNRESOLVED,))
        selected = query.channels if query.channels else CHANNELS_DEFAULT
        subject_ids: tuple[str, ...] | None = tuple(query.subject_ids) or None
        # A strength-only candidate cannot pass the relevance gate. Avoid fetching it
        # or letting it displace a topical match from the fusion pool.
        if query.require_relevance:
            selected = selected - {ChannelName.BASELINE}
        server_only = query.scope is Scope.SERVER
        if query.scope is Scope.GUILD:
            subject_ids = None  # guild-wide union: no subject restriction

        entity_slug = await self._resolve_entity_hint(query)
        if entity_slug is not None:
            # An explicit entity makes this a graph-shaped question: hop from
            # the entity node even on the default channel set (Graphiti-style
            # BFS from query entities), bounded by hop_depth / fan_out config.
            selected = frozenset({*selected, ChannelName.GRAPH_HOP})

        if query.audience is not None:
            # Relation aggregates are not audience-partitioned. Walking them can
            # reveal private relationships even when the final fact is public.
            selected = frozenset(name for name in selected if name is not ChannelName.GRAPH_HOP)

        # Identity-collapse map: subject reads expand to entity twins so a
        # member mentioned by name before speaking still recalls fully.
        linked_twins: dict[str, str] = {}
        if subject_ids or query.pair_ids:
            linked_twins = await self._store.entities_linked_to_users(query.guild_id)

        pair_fact_ids = await self._pair_intersection(query, linked_twins)

        outputs, degraded = await self._run_channels(
            selected,
            guild_id=query.guild_id,
            text=query.text or "",
            subject_ids=subject_ids,
            server_only=server_only,
            as_of=query.as_of,
            linked_twins=linked_twins,
            entity_seed=entity_slug,
        )

        if pair_fact_ids:
            outputs.append(
                ch.ChannelOutput(
                    channel=ChannelName.LINKS,
                    ranked_ids=tuple(pair_fact_ids),
                ),
            )
        if entity_slug is not None:
            outputs.append(await self._entity_hint_channel(query, entity_slug))

        ranked_channels = [
            RankedChannel(channel=out.channel, ranked_ids=out.ranked_ids)
            for out in outputs
            if out.ranked_ids
        ]
        fused = reciprocal_rank_fusion(
            ranked_channels,
            k=self._config.rrf_k,
            pool_size=self._config.rerank_pool_size,
        )
        # One fetch for the fused pool: feeds the strength component and is
        # reused by _materialize instead of a second get_facts round-trip.
        pool_records = await self._store.get_facts(query.guild_id, tuple(c.fact_id for c in fused))
        if subject_ids:
            # Only explicit links (including linked person aliases) or requested
            # graph traversal may expand a member query beyond the named owners.
            linked = {
                fid
                for out in outputs
                if out.channel in {ChannelName.LINKS, ChannelName.GRAPH_HOP}
                for fid in out.ranked_ids
            }
            pool_records = tuple(
                r for r in pool_records if r.subject_id in subject_ids or r.id in linked
            )
        if query.audience is not None:
            visibility = await self._audience_gate.check(
                query.guild_id, query.audience, pool_records
            )
            if visibility.status is not AccessStatus.READY:
                return _access_failure(visibility.status)
            pool_records = visibility.facts
        pool_records = await self._eligible_records(query, pool_records)
        eligible_ids = {record.id for record in pool_records}
        fused = [candidate for candidate in fused if candidate.fact_id in eligible_ids]
        semantic_map: dict[str, float] = {}
        lexical_map: dict[str, float] = {}
        entity_map: dict[str, float] = {}
        for out in outputs:
            semantic_map.update(out.semantic)
            lexical_map.update(out.lexical)
            entity_map.update(out.entity)

        scored = hybrid_rerank(
            fused,
            RerankInputs(
                semantic=semantic_map,
                lexical=lexical_map,
                entity=entity_map,
                strength=self._strength_map(pool_records),
            ),
            weight_semantic=self._config.weight_semantic,
            weight_lexical=self._config.weight_lexical,
            weight_entity=self._config.weight_entity,
            weight_strength=self._config.weight_strength,
        )
        if query.require_relevance:
            scored = [
                row
                for row in scored
                if (row[2][0] >= query.min_semantic_score or row[2][1] > 0 or row[2][2] > 0)
            ]
        scored, rerank_scores, rerank_failed = await self._apply_reranker(
            query, scored, pool_records
        )
        if self._reranker is not None and query.use_reranker and query.text and scored:
            # Provider I/O gives edits, withdrawals and purges time to land.
            # Scores apply only to the exact versions we sent for ranking.
            snapshots = {fact.id: fact for fact in pool_records}
            current = await self._store.get_facts(query.guild_id, tuple(snapshots))
            unchanged = tuple(fact for fact in current if snapshots.get(fact.id) == fact)
            pool_records = await self._eligible_records(query, unchanged)
        hop_paths: dict[str, tuple[str, ...]] = {}
        for out in outputs:
            hop_paths.update(out.hop_paths)
        result = await self._materialize(
            query,
            scored,
            degraded,
            records=pool_records,
            rerank_scores=rerank_scores,
            hop_paths=hop_paths,
        )
        if rerank_failed:
            result = result.model_copy(
                update={"warnings": (*result.warnings, RecallWarning.RERANKER_UNAVAILABLE)}
            )
        return result

    async def _eligible_records(
        self, query: RecallQuery, records: tuple[FactRecord, ...]
    ) -> tuple[FactRecord, ...]:
        """Screen the whole candidate pool before any external ranking call."""
        moment = query.as_of or (self._clock.now() if self._clock else datetime.now(UTC))
        excluded = set(query.exclude_ids)
        candidates = tuple(
            record
            for record in records
            if record.guild_id == query.guild_id
            and (query.scope is not Scope.SERVER or record.subject_id is None)
            and record.is_valid_at(moment)
            and (query.as_of is not None or record.is_active)
            and (not excluded or not excluded.intersection(fact_participants(record)))
        )
        visible = await self._subjects.filter_records(query.guild_id, candidates)
        if self._is_subject_blocked is None:
            return visible
        # A caller may supply additional application-specific restrictions.
        users = dict.fromkeys(uid for row in visible for uid in fact_participants(row))
        blocked = {uid for uid in users if await self._is_subject_blocked(query.guild_id, uid)}
        return tuple(row for row in visible if not blocked.intersection(fact_participants(row)))

    async def _apply_reranker(
        self,
        query: RecallQuery,
        scored: list[RerankResult],
        records: tuple[FactRecord, ...],
    ) -> tuple[list[RerankResult], dict[str, float], bool]:
        """Optional L2 cross-encoder over the fused pool. Degrades to hybrid order."""
        if not query.use_reranker or self._reranker is None or not query.text or not scored:
            return scored, {}, False
        pool_size = min(self._config.reranker_pool_size, len(scored))
        pool = scored[:pool_size]
        record_by_id = {record.id: record for record in records}
        # get_facts drops missing ids (stale vector/graph hits). Score only
        # stored docs; zip against that aligned list, never the full pool.
        aligned = [item for item in pool if item[0] in record_by_id]
        documents = [record_by_id[item[0]].text for item in aligned]
        if not documents:
            return scored, {}, False
        try:
            async with asyncio.timeout(self._config.reranker.timeout_seconds):
                scores = await self._reranker.score(query.text, documents)
            if len(scores) != len(aligned):
                logger.warning(
                    "reranker returned %d scores for %d documents", len(scores), len(aligned)
                )
                return scored, {}, True
            threshold = self._config.reranker_threshold
            reranked: list[tuple[float, RerankResult]] = []
            rerank_scores: dict[str, float] = {}
            for item, rerank_score in zip(aligned, scores, strict=True):
                if threshold is not None and rerank_score < threshold:
                    continue
                reranked.append((rerank_score, item))
                rerank_scores[item[0]] = rerank_score
            reranked.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _score, item in reranked] + scored[pool_size:], rerank_scores, False
        except Exception as exc:
            logger.warning(
                "reranker failed; degrading to hybrid order error=%s deadline_seconds=%s",
                type(exc).__name__,
                self._config.reranker.timeout_seconds,
            )
            return scored, {}, True

    def _strength_map(self, records: tuple[FactRecord, ...]) -> dict[str, float]:
        """Recency-aware strength: Ebbinghaus retention times log-scaled strength."""
        if self._clock is None:
            return {}
        now = self._clock.now()
        return {
            record.id: strength_signal(
                strength=record.strength,
                retention_value=retention(
                    last_reinforced_at=record.last_reinforced_at or record.created_at or now,
                    now=now,
                    strength=record.strength,
                    stability_days=self._stability_days,
                ),
            )
            for record in records
        }

    async def _run_channels(
        self,
        selected: ChannelSet,
        *,
        guild_id: str,
        text: str,
        subject_ids: tuple[str, ...] | None,
        server_only: bool,
        as_of: datetime | None = None,
        linked_twins: dict[str, str] | None = None,
        entity_seed: str | None = None,
    ) -> tuple[list[ch.ChannelOutput], list[ChannelName]]:
        from icelake.graph.collapse import twin_refs
        from icelake.models.graph import NodeType

        tasks: dict[ChannelName, object] = {}
        twins = linked_twins or {}
        subject_refs: tuple[NodeRef, ...] = tuple(
            ref for user_id in (subject_ids or ()) for ref in twin_refs(user_id, twins)
        )

        if ChannelName.VECTOR in selected:
            tasks[ChannelName.VECTOR] = ch.vector_channel(
                vectors=self._vectors,
                embedder=self._embedder,
                guild_id=guild_id,
                query_text=text,
                subject_ids=None if server_only else subject_ids,
                server_only=server_only,
                limit=self._config.recall_limit,
                candidate_cap=self._config.candidate_cap,
            )
        if ChannelName.KEYWORD in selected:
            tasks[ChannelName.KEYWORD] = ch.keyword_channel(
                store=self._store,
                guild_id=guild_id,
                query_text=text,
                subject_ids=None if server_only else subject_ids,
                server_only=server_only,
                limit=self._config.recall_limit,
                as_of=as_of,
            )
        if ChannelName.LINKS in selected and subject_refs:
            tasks[ChannelName.LINKS] = ch.links_channel(
                store=self._store,
                guild_id=guild_id,
                refs=subject_refs,
                limit=self._config.recall_limit,
            )
        if ChannelName.BASELINE in selected:
            tasks[ChannelName.BASELINE] = ch.baseline_channel(
                store=self._store,
                guild_id=guild_id,
                subject_ids=subject_ids,
                server_only=server_only,
                limit=self._config.max_per_subject * max(1, len(subject_ids or (1,))),
            )
        hop_seeds: tuple[NodeRef, ...] = subject_refs + (
            ((NodeType.ENTITY, entity_seed),) if entity_seed else ()
        )
        if ChannelName.GRAPH_HOP in selected and hop_seeds:
            tasks[ChannelName.GRAPH_HOP] = ch.graph_hop_channel(
                store=self._store,
                guild_id=guild_id,
                seed_refs=hop_seeds,
                depth=self._config.hop_depth,
                fan_out_per_node=self._config.fan_out_per_node,
                limit=self._config.recall_limit,
            )
        if ChannelName.ENTITY in selected:
            tasks[ChannelName.ENTITY] = ch.entity_channel(
                topics=self._config.topics,
                store=self._store,
                guild_id=guild_id,
                query_text=text,
                limit=self._config.recall_limit,
            )

        keys = list(tasks)
        coros: list[Coroutine[Any, Any, ch.ChannelOutput]] = [
            tasks[key]  # type: ignore[misc]
            for key in keys
        ]
        results = await asyncio.gather(
            *(
                asyncio.wait_for(coro, timeout=self._config.channel_timeout_seconds)
                for coro in coros
            ),
            return_exceptions=True,
        )
        outputs: list[ch.ChannelOutput] = []
        degraded: list[ChannelName] = []
        for key, result in zip(keys, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning(
                    "channel %s raised error=%s deadline_seconds=%s",
                    key,
                    type(result).__name__,
                    self._config.channel_timeout_seconds,
                )
                degraded.append(key)
                continue
            outputs.append(result)
        return outputs, degraded

    async def _pair_intersection(
        self, query: RecallQuery, linked_twins: dict[str, str]
    ) -> list[str]:
        """Facts joined to BOTH users of each ``pair_ids`` pair (Q3/Q2 link-intersect).

        Each side reads its user node plus entity twins (one batched
        ``links_for_nodes``), so a member's pre-speech twin facts count.
        Each distinct user is read once, so storage calls grow with users.
        """
        if not query.pair_ids:
            return []
        from icelake.graph.collapse import twin_refs

        async def linked_ids(user_id: str) -> set[str]:
            return {
                record.id
                for _row, record in await self._store.links_for_nodes(
                    query.guild_id,
                    twin_refs(user_id, linked_twins),
                    active_only=True,
                    limit_per_node=self._config.recall_limit,
                )
            }

        users = tuple(dict.fromkeys(uid for pair in query.pair_ids for uid in pair))
        linked = dict(
            zip(users, await asyncio.gather(*(linked_ids(uid) for uid in users)), strict=True)
        )
        intersections = [sorted(linked[a] & linked[b]) for a, b in query.pair_ids if a != b]
        ranked: list[str] = []
        seen: set[str] = set()
        for fact_ids in intersections:
            for fact_id in fact_ids:
                if fact_id not in seen:
                    seen.add(fact_id)
                    ranked.append(fact_id)
        return ranked

    async def _resolve_entity_hint(self, query: RecallQuery) -> str | None:
        """Resolve ``entity_hint`` surface name to a canonical slug (Q5)."""
        from icelake.identity.aliases import alias_slug, normalize_alias

        if not query.entity_hint:
            return None
        normalized = normalize_alias(query.entity_hint)
        slug = await self._store.resolve_entity_alias(query.guild_id, normalized)
        return slug or alias_slug(query.entity_hint)

    async def _entity_hint_channel(
        self,
        query: RecallQuery,
        slug: str,
    ) -> ch.ChannelOutput:
        from icelake.models.graph import NodeType

        linked = await self._store.links_for_nodes(
            query.guild_id,
            tuple((NodeType.ENTITY, key) for key in self._config.topics.variants(slug)),
            active_only=True,
            limit_per_node=self._config.recall_limit,
        )
        ids = tuple(dict.fromkeys(record.id for _row, record in linked))[
            : self._config.recall_limit
        ]
        return ch.ChannelOutput(
            channel=ChannelName.ENTITY, ranked_ids=ids, entity=dict.fromkeys(ids, 1.0)
        )

    async def _materialize(
        self,
        query: RecallQuery,
        scored: list[RerankResult],
        degraded: list[ChannelName],
        *,
        records: tuple[FactRecord, ...],
        rerank_scores: dict[str, float] | None = None,
        hop_paths: dict[str, tuple[str, ...]] | None = None,
    ) -> RecallResult:
        fact_ids = [fact_id for fact_id, score, _, _ in scored]
        if query.audience is not None:
            visibility = await self._audience_gate.check(query.guild_id, query.audience, records)
            if visibility.status is not AccessStatus.READY:
                return _access_failure(visibility.status)
            records = visibility.facts
        by_id = {record.id: record for record in records}
        scores = {fact_id: score for fact_id, score, _, _ in scored}
        components_map = {fact_id: comps for fact_id, _, comps, _ in scored}
        channels_map = {fact_id: chans for fact_id, _, _, chans in scored}
        rerank_scores = rerank_scores or {}

        per_subject: dict[str, int] = {}
        facts: list[ScoredFact] = []
        warnings = [RecallWarning.DEGRADED_CHANNEL] if degraded else []
        trimmed = False
        for fact_id in fact_ids:
            record = by_id.get(fact_id)
            if record is None:
                continue
            if scores[fact_id] < query.min_score:
                continue
            cap_key = record.subject_id or "__server__"
            if per_subject.get(cap_key, 0) >= query.max_per_subject:
                continue
            if len(facts) >= query.top_k:
                trimmed = True
                break
            per_subject[cap_key] = per_subject.get(cap_key, 0) + 1
            comps = components_map.get(fact_id, (0.0, 0.0, 0.0, 0.0))
            facts.append(
                ScoredFact(
                    fact=record,
                    score=scores[fact_id],
                    components=ScoreComponents(
                        semantic=comps[0],
                        lexical=comps[1],
                        entity=comps[2],
                        strength=comps[3],
                    ),
                    matched_channels=channels_map.get(fact_id, ()),
                    hop_path=(hop_paths or {}).get(fact_id, ()),
                    rerank_score=rerank_scores.get(fact_id),
                )
            )
        if trimmed:
            warnings.append(RecallWarning.BUDGET_TRIMMED)
        if self._on_recalled is not None and facts:
            try:
                await self._on_recalled([f.fact.id for f in facts])
            except Exception:
                logger.warning("on_recalled callback failed", exc_info=True)
        return RecallResult(
            facts=tuple(facts),
            degraded_channels=tuple(degraded),
            warnings=tuple(warnings),
        )


__all__ = ["RecallService"]


def _access_failure(status: AccessStatus) -> RecallResult:
    warning = (
        RecallWarning.ACCESS_UNAVAILABLE
        if status is AccessStatus.UNAVAILABLE
        else RecallWarning.ACCESS_RESTRICTED
    )
    return RecallResult(warnings=(warning,))
