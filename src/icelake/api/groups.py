"""Identity, graph and admin API groups (API.md Parts 8-10)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from itertools import batched
from pathlib import Path
from typing import Any

from icelake.errors import StorageUnavailableError
from icelake.governance import fact_participants
from icelake.graph.collapse import collapse_edges, twin_refs
from icelake.graph.discovery import Edges, TopicReader
from icelake.graph.episodes import Firsthand
from icelake.graph.topics import TopicCatalog, TopicIntent
from icelake.identity.aliases import normalize_alias, weight_for_source
from icelake.identity.guards import BotGuard, ConsentPolicy, SubjectGate
from icelake.identity.resolver import IdentityResolver
from icelake.models.admin import MemoryExport, PurgeReport
from icelake.models.backup import BackupManifest
from icelake.models.common import Page
from icelake.models.facts import FactRecord
from icelake.models.graph import (
    EntityKind,
    EntityUsers,
    NeighborInfo,
    NodeType,
    Polarity,
    RelationEdge,
    SimilarUser,
    StanceSummary,
)
from icelake.models.identity import AliasRecord, AliasSource, Resolution
from icelake.models.recovery import ProjectionJob
from icelake.permissions import AccessStatus, Audience, AudienceGate, MemoryAccessError
from icelake.ports.backup import BackupProvider
from icelake.ports.clock import Clock, SystemClock
from icelake.ports.queue import IngestQueue
from icelake.ports.store import MemoryStore, NodeRef
from icelake.ports.vectors import VectorIndex


async def _noop_gate() -> None:
    """Default gate: no-op (used when the facade wires no lifecycle)."""


class IdentityApi:
    """Name ↔ hardened ID resolution — the ``memory.identity.*`` namespace."""

    def __init__(
        self,
        store: MemoryStore,
        startup_gate: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        self._store = store
        self._gate = startup_gate or _noop_gate
        self._resolver = IdentityResolver(store)

    async def resolve(self, guild_id: str, identifier: str) -> Resolution:
        await self._gate()
        return await self._resolver.resolve(guild_id, identifier)

    async def register_alias(
        self,
        guild_id: str,
        user_id: str,
        alias: str,
        source: AliasSource = AliasSource.DISPLAY_NAME,
    ) -> None:
        await self._gate()
        alias_norm = normalize_alias(alias)
        if not alias_norm:
            return
        weight = weight_for_source(source, surface=alias)
        await self._store.upsert_alias(guild_id, alias_norm, user_id, source, weight)
        await self._reconcile_person_entity(guild_id, alias_norm)

    async def _reconcile_person_entity(self, guild_id: str, alias_norm: str) -> None:
        """Bridge (or unbridge) a PERSON entity twin as the name's resolution changes.

        Extraction can mint a person-entity from a third-party mention before
        the member ever speaks. When the alias uniquely resolves to a member,
        the entity IS that member — link it so graph reads collapse the twin
        onto the user node. When the name is ambiguous (a second member
        registers it), any existing bridge is cleared: an ambiguous name owns
        no twin (grounded-or-silent — never guess which member it is).
        """
        slug = await self._store.resolve_entity_alias(guild_id, alias_norm)
        if slug is None:
            return
        entity = await self._store.get_entity(guild_id, slug)
        if entity is None or entity.kind is not EntityKind.PERSON:
            return
        owner = await self._resolver.unique_member_alias(guild_id, alias_norm)
        if entity.linked_user_id != owner:
            await self._store.link_entity_to_user(guild_id, slug, owner)

    async def handle_member_rename(
        self,
        guild_id: str,
        user_id: str,
        new_display_name: str,
    ) -> None:
        """Re-index a rename: new name binds strongly; old aliases stop accruing."""
        normalized = normalize_alias(new_display_name)
        if not normalized:
            return
        existing = await self._store.resolve_alias_candidates(guild_id, normalized)
        if not any(record.user_id == user_id for record in existing):
            from icelake.identity.aliases import weight_for_source

            await self._store.upsert_alias(
                guild_id,
                normalized,
                user_id,
                AliasSource.DISPLAY_NAME,
                weight_for_source(AliasSource.DISPLAY_NAME, surface=normalized),
            )
        await self._reconcile_person_entity(guild_id, normalized)

    async def aliases_of(self, guild_id: str, user_id: str) -> tuple[AliasRecord, ...]:
        return await self._store.aliases_for_user(guild_id, user_id)

    async def display_name(self, guild_id: str, user_id: str) -> str | None:
        """Strongest known alias for operator-facing labels (None if unknown)."""
        from icelake.identity.aliases import strongest_alias

        records = await self._store.aliases_for_user(guild_id, user_id)
        return strongest_alias(
            tuple(
                r
                for r in records
                if r.source
                in {
                    AliasSource.DISCORD_USERNAME,
                    AliasSource.DISPLAY_NAME,
                    AliasSource.BACKFILL,
                }
            )
        )


class GraphApi:
    """Relations, stances and discovery — the ``memory.graph.*`` namespace."""

    def __init__(
        self,
        *,
        store: MemoryStore,
        startup_gate: Callable[[], Coroutine[Any, Any, None]] | None = None,
        subject_gate: SubjectGate | None = None,
        audience_gate: AudienceGate | None = None,
        audience: Audience | None = None,
        topics: TopicCatalog | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._clock = clock or SystemClock()
        self._audience_gate = audience_gate or AudienceGate()
        self._topics = topics or TopicCatalog()
        self._audience = audience
        self._store = store
        self._gate = startup_gate or _noop_gate
        self._subject_gate = subject_gate or SubjectGate(BotGuard(), ConsentPolicy(store))

    def for_audience(self, audience: Audience) -> GraphApi:
        """Create a request-scoped graph view for public output.

        Every traversed edge must have fully visible evidence. Aggregated edges
        mixing private and public sources are withheld, including their weights.
        No mutable request scope is shared between concurrent turns.
        """
        return GraphApi(
            topics=self._topics,
            store=self._store,
            startup_gate=self._gate,
            subject_gate=self._subject_gate,
            audience_gate=self._audience_gate,
            audience=audience,
            clock=self._clock,
        )

    async def _collapse(
        self,
        guild_id: str,
        edges: tuple[RelationEdge, ...],
        *,
        linked: dict[str, str] | None = None,
        firsthand: Firsthand | None = None,
    ) -> tuple[RelationEdge, ...]:
        """Rewrite entity endpoints that are bridged members into user nodes."""
        await self._gate()
        if linked is None:
            linked = await self._store.entities_linked_to_users(guild_id)
        edges = collapse_edges(edges, linked)
        evidence_ids = tuple(dict.fromkeys(fid for edge in edges for fid in edge.evidence_fact_ids))
        records = await self._store.get_facts(guild_id, evidence_ids) if evidence_ids else ()
        if self._audience is not None:
            records = await self._audience_gate.filter(guild_id, self._audience, records)
        participants = {uid for record in records for uid in fact_participants(record)}
        participants.update(
            uid
            for edge in edges
            for kind, uid in ((edge.src_type, edge.src_id), (edge.dst_type, edge.dst_id))
            if kind is NodeType.USER
        )
        allowed = await self._subject_gate.allowed_ids(guild_id, participants)
        now = self._clock.now()
        eligible = {
            record.id: record.version
            for record in records
            if record.is_active
            and record.is_valid_at(now)
            and allowed.issuperset(fact_participants(record))
        }
        if firsthand:
            for record in records:
                if record.id in eligible:
                    firsthand.observe(record)
        return tuple(
            edge.model_copy(
                update={
                    "evidence_versions": tuple(
                        (fid, eligible[fid]) for fid in edge.evidence_fact_ids
                    )
                }
            )
            if self._audience is not None
            else edge
            for edge in edges
            if (edge.src_type is not NodeType.USER or edge.src_id in allowed)
            and (edge.dst_type is not NodeType.USER or edge.dst_id in allowed)
            and (
                bool(edge.evidence_fact_ids) and set(edge.evidence_fact_ids).issubset(eligible)
                if self._audience is not None
                else not edge.evidence_fact_ids
                or bool(eligible.keys() & set(edge.evidence_fact_ids))
            )
        )

    async def _topics_for(
        self, guild_id: str, intent: TopicIntent = TopicIntent.ANY
    ) -> TopicReader:
        await self._gate()
        linked = await self._store.entities_linked_to_users(guild_id)

        firsthand = (
            Firsthand(self._clock.now())
            if intent in (TopicIntent.RECURRING, TopicIntent.EXPERIENCE)
            else None
        )

        async def verify(edges: Edges) -> Edges:
            return await self._collapse(guild_id, edges, linked=linked, firsthand=firsthand)

        return TopicReader(self._store, guild_id, linked, self._topics, verify, firsthand)

    async def _incident(
        self, guild_id: str, user_id: str, *, limit: int
    ) -> tuple[RelationEdge, ...]:
        """All edges touching a member: their user node plus every entity twin.

        This is the single read seam that makes person queries complete — a
        member mentioned by name before they spoke lives as an entity twin,
        and those edges count too.
        """
        await self._gate()
        linked = await self._store.entities_linked_to_users(guild_id)
        refs = twin_refs(user_id, linked)
        # Stale or restricted proofs must not consume the entire display window.
        window = max(limit, 512)
        if len(refs) == 1:
            raw = await self._store.incident_edges(guild_id, refs[0], limit=window)
        else:
            raw = await self._store.incident_edges_many(guild_id, refs, limit_per_node=window)
        return (await self._collapse(guild_id, raw, linked=linked))[:limit]

    async def between(
        self,
        guild_id: str,
        src_user_id: str,
        dst_user_id: str,
    ) -> tuple[RelationEdge, ...]:
        """Active edges between two users in BOTH directions, weight-ranked.

        Relationships are asymmetric in storage (a→b and b→a are distinct
        edges) but symmetric in user expectation: "between alice and bob"
        means everything connecting them. Entity twins collapse to their
        linked member before the pair filter, so a stored user→entity edge
        counts when the entity is the other person.
        """
        await self._gate()
        linked = await self._store.entities_linked_to_users(guild_id)
        left = twin_refs(src_user_id, linked)
        right = twin_refs(dst_user_id, linked)
        if len(left) * len(right) > 64:
            raise StorageUnavailableError("Too many linked identities to verify the pair")
        pairs = (pair for a in left for b in right for pair in ((a, b), (b, a)))
        raw: list[RelationEdge] = []
        for batch in batched(pairs, 8):
            rows = await asyncio.gather(
                *(self._store.edges_between(guild_id, a, b) for a, b in batch)
            )
            raw.extend(edge for group in rows for edge in group)
        visible = await self._collapse(guild_id, tuple(raw), linked=linked)
        return tuple(sorted(visible, key=lambda e: (-e.weight, e.src_id, e.verb)))

    async def interaction_facts(
        self, guild_id: str, user_ids: tuple[str, ...], *, limit_per_user: int = 256
    ) -> tuple[FactRecord, ...]:
        """Read visible observations involving these members, including incoming mentions.

        A link is a retrieval hint only. Callers must check the primary author's
        actual mention or reply before counting any contact.
        """
        if self._audience is None:
            raise MemoryAccessError(AccessStatus.RESTRICTED)
        if not 1 <= limit_per_user <= 512 or not 1 <= len(user_ids) <= 24:
            raise ValueError("Request 1-24 members and 1-512 records per member")
        await self._gate()
        nodes = tuple((NodeType.USER, uid) for uid in dict.fromkeys(user_ids))
        rows = await self._store.links_for_nodes(guild_id, nodes, limit_per_node=limit_per_user)
        now = self._clock.now()
        records = {
            fact.id: fact
            for link, fact in rows
            if link.node_id in user_ids
            and fact.guild_id == guild_id
            and fact.is_active
            and fact.is_valid_at(now)
        }
        eligible = await self._subject_gate.filter_records(guild_id, tuple(records.values()))
        result = await self._audience_gate.check(guild_id, self._audience, eligible)
        if result.status is AccessStatus.UNAVAILABLE:
            raise MemoryAccessError(result.status)
        return result.facts

    async def relations_of(
        self,
        guild_id: str,
        user_id: str,
        *,
        limit: int = 50,
    ) -> tuple[RelationEdge, ...]:
        return await self._incident(guild_id, user_id, limit=limit)

    async def entity_stances(
        self,
        guild_id: str,
        entity_name_or_slug: str,
        *,
        limit: int = 100,
    ) -> StanceSummary:
        from icelake.identity.aliases import alias_slug

        await self._gate()
        slug = await self._store.resolve_entity_alias(
            guild_id,
            normalize_alias(entity_name_or_slug),
        )
        if slug is None:
            slug = alias_slug(entity_name_or_slug)
        reader = await self._topics_for(guild_id)
        slug = self._topics.canonical(slug)
        edges = await reader.members(slug, TopicIntent.ANY, limit)
        entity = await self._store.get_entity(guild_id, slug)
        return StanceSummary(
            entity_slug=slug,
            entity_name=entity.name if entity else entity_name_or_slug,
            positive=tuple(e for e in edges if e.polarity is Polarity.POSITIVE),
            negative=tuple(e for e in edges if e.polarity is Polarity.NEGATIVE),
            other=tuple(e for e in edges if e.polarity is Polarity.NEUTRAL),
            total_evidence=sum(e.occurrences for e in edges),
        )

    async def shared(
        self,
        guild_id: str,
        left_user_id: str,
        right_user_id: str,
        *,
        limit: int = 10,
    ) -> tuple[RelationEdge, ...]:
        """Left member's entity edges that the right member also touches.

        Identity-collapsed and weight-ranked. Prefer ``shared_attributions``
        when the consumer needs both stances (agreement vs disagreement).
        """
        left, _right = await self.shared_attributions(
            guild_id, left_user_id, right_user_id, limit=limit
        )
        return left

    async def shared_attributions(
        self,
        guild_id: str,
        left_user_id: str,
        right_user_id: str,
        *,
        limit: int = 10,
    ) -> tuple[tuple[RelationEdge, ...], tuple[RelationEdge, ...]]:
        """Both members' edges over the entities they share (pair form of
        ``shared_n``). Polarity is preserved so callers can show agreement
        vs disagreement."""
        left, right = await self.shared_n(guild_id, (left_user_id, right_user_id), limit=limit)
        return left, right

    async def shared_n(
        self,
        guild_id: str,
        user_ids: tuple[str, ...],
        *,
        limit: int = 10,
        intent: TopicIntent = TopicIntent.ANY,
    ) -> tuple[tuple[RelationEdge, ...], ...]:
        """Entity edges over the intersection of ALL members' hubs (N-way).

        A hub survives only when every member touches it — this is the true
        intersection, not a union of pairwise overlaps. Reads page over each
        member, identity-collapsed so a member named as an entity never counts
        as a shared hobby. Output aligns with ``user_ids`` order.
        """
        ids = tuple(dict.fromkeys(user_ids))
        if len(ids) < 2:
            return tuple(() for _ in ids)
        intent = TopicIntent(intent)
        reader = await self._topics_for(guild_id, intent)
        return await reader.shared(ids, limit, intent)

    async def users_for_entity(
        self,
        guild_id: str,
        entity_name_or_slug: str,
        *,
        limit: int = 100,
        intent: TopicIntent = TopicIntent.ANY,
    ) -> EntityUsers:
        """Every member connected to a thing — the "who likes golf?" read.

        Stance buckets come from typed relation edges (``likes`` → positive,
        ``dislikes`` → negative, neutral verbs like ``plays`` → other).
        ``mentioned`` covers members whose facts touch the entity through
        incidence links without a typed stance. Identity-collapsed: a member
        bridged to an entity twin appears as their user ID, never both.
        """
        from icelake.identity.aliases import alias_slug

        await self._gate()
        slug = await self._store.resolve_entity_alias(
            guild_id,
            normalize_alias(entity_name_or_slug),
        )
        if slug is None:
            slug = alias_slug(entity_name_or_slug)
        intent = TopicIntent(intent)
        reader = await self._topics_for(guild_id, intent)
        slug = self._topics.canonical(slug)
        edges = await reader.members(slug, intent, limit)
        entity = await self._store.get_entity(guild_id, slug)
        linked_rows = (
            await self._store.links_for_nodes(
                guild_id,
                tuple(
                    (NodeType.ENTITY, term)
                    for term in self._topics.variants(slug)
                    if term not in reader.linked
                ),
                active_only=True,
                limit_per_node=limit,
            )
            if intent is TopicIntent.ANY
            else ()
        )

        def bucket(polarity: Polarity) -> tuple[str, ...]:
            return tuple(
                dict.fromkeys(
                    edge.src_id
                    for edge in edges
                    if edge.polarity is polarity and edge.src_type is NodeType.USER
                )
            )

        now = self._clock.now()
        records = await self._subject_gate.filter_records(
            guild_id,
            tuple(
                record
                for _row, record in linked_rows
                if record.is_active and record.is_valid_at(now)
            ),
        )
        if self._audience is not None:
            records = await self._audience_gate.filter(guild_id, self._audience, records)
        named = {e.src_id for e in edges}
        extras: set[str] = set()
        selected = []
        for record in records:
            ids = {u for u in (record.subject_id, record.attribution.speaker_id) if u}
            if ids and len(named | extras | ids) <= limit:
                extras.update(ids)
                selected.append(record)
        records = tuple(selected)
        mentioned = tuple(
            dict.fromkeys(
                user_id
                for record in records
                for user_id in (record.subject_id, record.attribution.speaker_id)
                if user_id
            )
        )
        return EntityUsers(
            entity_slug=slug,
            entity_name=entity.name if entity else entity_name_or_slug,
            positive=bucket(Polarity.POSITIVE),
            negative=bucket(Polarity.NEGATIVE),
            other=bucket(Polarity.NEUTRAL),
            mentioned=mentioned,
            total_evidence=sum(edge.occurrences for edge in edges),
            relations=edges,
            evidence_versions=tuple(
                dict.fromkeys(
                    [v for e in edges for v in e.evidence_versions]
                    + [(r.id, r.version) for r in records]
                )
            ),
            evidence_fact_ids=tuple(
                dict.fromkeys(
                    [fid for edge in edges for fid in edge.evidence_fact_ids]
                    + [r.id for r in records]
                )
            ),
        )

    async def similar_users(
        self,
        guild_id: str,
        user_id: str,
        *,
        limit: int = 10,
    ) -> tuple[SimilarUser, ...]:
        """Rank shared stances. Opposed tastes and unrelated neutral actions differ."""
        from icelake.graph.traversal import jaccard_similarity

        def trait(edge: RelationEdge) -> tuple[str, Polarity, str]:
            return (
                edge.dst_id,
                edge.polarity,
                edge.verb if edge.polarity is Polarity.NEUTRAL else "",
            )

        seed_edges = await self._incident(guild_id, user_id, limit=200)
        seed_traits = frozenset(
            trait(edge) for edge in seed_edges if edge.dst_type is NodeType.ENTITY
        )
        seed_entities = dict.fromkeys(
            edge.dst_id for edge in seed_edges if edge.dst_type is NodeType.ENTITY
        )
        if not seed_entities:
            return ()

        inbound = await self._store.edges_to_nodes(
            guild_id,
            tuple((NodeType.ENTITY, slug) for slug in list(seed_entities)[:50]),
        )
        inbound = await self._collapse(guild_id, inbound)
        candidates = dict.fromkeys(
            edge.src_id
            for edge in inbound
            if edge.src_type is NodeType.USER
            and edge.src_id != user_id
            and trait(edge) in seed_traits
        )
        if not candidates:
            return ()

        candidate_edges = await self._store.incident_edges_many(
            guild_id,
            tuple((NodeType.USER, c) for c in list(candidates)[:100]),
            limit_per_node=200,
        )
        candidate_edges = await self._collapse(guild_id, candidate_edges)
        entities_by_user: dict[str, set[tuple[str, Polarity, str]]] = {}
        for edge in candidate_edges:
            if (
                edge.src_id in candidates
                and edge.src_type is NodeType.USER
                and edge.dst_type is NodeType.ENTITY
            ):
                entities_by_user.setdefault(edge.src_id, set()).add(trait(edge))

        scored = [
            SimilarUser(user_id=candidate, score=round(score, 4))
            for candidate, entity_set in entities_by_user.items()
            if (score := jaccard_similarity(seed_traits, frozenset(entity_set))) > 0
        ]
        scored.sort(key=lambda hit: (-hit.score, hit.user_id))
        return tuple(scored[:limit])

    async def neighbors(
        self,
        guild_id: str,
        user_id: str,
        *,
        depth: int = 2,
        limit_per_hop: int = 24,
    ) -> tuple[NeighborInfo, ...]:
        """Discover one representative visible path per destination."""
        return await self._paths(guild_id, user_id, depth, limit_per_hop, all_relations=False)

    async def knowledge_paths(
        self, guild_id: str, user_id: str, *, depth: int = 2, limit_per_hop: int = 24
    ) -> tuple[NeighborInfo, ...]:
        """Inspect every visible arrow within the bounded neighbourhood, including parallels."""
        if not 1 <= depth <= 3 or not 1 <= limit_per_hop <= 512:
            raise ValueError("Request 1-3 hops with 1-512 relations per member")
        return await self._paths(guild_id, user_id, depth, limit_per_hop, all_relations=True)

    async def _paths(
        self, guild_id: str, user_id: str, depth: int, limit_per_hop: int, *, all_relations: bool
    ) -> tuple[NeighborInfo, ...]:
        """Expand one audience-checked frontier at a time, batching storage reads."""
        from icelake.graph.traversal import (
            group_incident,
            hop_neighbors,
            node_key,
            opposite_endpoint,
        )

        await self._gate()
        linked = await self._store.entities_linked_to_users(guild_id)
        seed: NodeRef = (NodeType.USER, user_id)
        adjacency: dict[str, list[RelationEdge]] = {}
        frontier = [seed]
        visited = {seed}
        for _ in range(max(1, depth)):
            if not frontier:
                break
            next_frontier: list[NodeRef] = []
            # Expand at most 64 hubs per level. Overscan before filtering,
            # with a smaller per-node window for broad frontiers.
            batch = frontier[:64]
            refs = (
                *batch,
                *(
                    (NodeType.ENTITY, slug)
                    for slug, uid in linked.items()
                    if (NodeType.USER, uid) in batch
                ),
            )
            raw = await self._store.incident_edges_many(
                guild_id, refs, limit_per_node=max(limit_per_hop, min(512, 4096 // len(refs)))
            )
            visible = await self._collapse(guild_id, raw, linked=linked)
            for node, edges in group_incident(batch, visible, all_relations=all_relations).items():
                key = node_key(node[0].value, node[1])
                adjacency[key] = edges[:limit_per_hop]
                for edge in adjacency[key]:
                    child = opposite_endpoint(edge, key)
                    if child not in visited:
                        visited.add(child)
                        next_frontier.append(child)
            frontier = next_frontier
        return hop_neighbors(
            node_key(NodeType.USER.value, user_id),
            adjacency,
            depth=max(1, depth),
            fan_out_per_node=limit_per_hop,
            all_relations=all_relations,
        )


class AdminApi:
    """Consent, purge, export — the ``memory.admin.*`` namespace."""

    def __init__(
        self,
        store: MemoryStore,
        startup_gate: Callable[[], Coroutine[Any, Any, None]] | None = None,
        queue: IngestQueue | None = None,
        vectors: VectorIndex | None = None,
    ) -> None:
        self._store = store
        self._gate = startup_gate or _noop_gate
        self._queue = queue
        self._vectors = vectors

    async def set_opt_out(self, guild_id: str, user_id: str, opted_out: bool) -> None:
        await self._gate()
        await self._store.set_opt_out(guild_id, user_id, opted_out)

    async def get_opt_out(self, guild_id: str, user_id: str) -> bool:
        await self._gate()
        return await self._store.get_opt_out(guild_id, user_id)

    async def purge_user(
        self,
        guild_id: str,
        user_id: str,
        *,
        dry_run: bool = True,
    ) -> PurgeReport:
        await self._gate()
        report = await self._store.purge_user_data(guild_id, user_id, dry_run=dry_run)
        if not dry_run and self._queue is not None:
            messages_removed = await self._queue.drop_governance(guild_id, user_id)
            report = report.model_copy(
                update={"messages_removed": report.messages_removed + messages_removed}
            )
        return report

    async def backup(self, directory: Path) -> BackupManifest:
        """Snapshot a built-in SQLite deployment into a new directory.

        Independent queue/vector resources need coordinated provider snapshots.
        Mongo deployments use MongoReplicaBackup or managed service backups.
        """
        await self._gate()
        if not isinstance(self._store, BackupProvider):
            raise NotImplementedError("use the deployment's native backup adapter")
        if self._queue is not None and self._queue is not getattr(self._store, "queue", None):
            raise ValueError("independent queue requires its own coordinated backup")
        if self._vectors is not None and self._vectors is not getattr(self._store, "vectors", None):
            raise ValueError("independent vector index requires its own backup or rebuild plan")
        return await self._store.backup(directory)

    async def import_guild(self, export: MemoryExport) -> int:
        """Import portable content; this is NOT operational backup restoration."""
        await self._gate()
        async with self._store.transaction():
            result = await self._store.import_guild(export.facts, export.entities, export.relations)
            for record in export.facts:
                await self._store.enqueue_projection(
                    ProjectionJob(
                        guild_id=record.guild_id, fact_id=record.id, version=record.version
                    )
                )
        return result

    async def export_guild(self, guild_id: str) -> MemoryExport:
        from datetime import datetime

        await self._gate()
        facts, entities, relations = await self._store.export_guild(guild_id)
        return MemoryExport(
            guild_id=guild_id,
            exported_at=datetime.now().astimezone(),
            facts=facts,
            entities=entities,
            relations=relations,
        )


__all__ = ["AdminApi", "GraphApi", "IdentityApi", "Page"]
