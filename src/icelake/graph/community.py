"""A page of attributable member profiles and connections within that page."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import batched

from icelake.errors import StorageUnavailableError
from icelake.governance import fact_participants
from icelake.graph.collapse import collapse_edges
from icelake.graph.topics import TopicCatalog, overview_verb
from icelake.models.common import FrozenModel
from icelake.models.facts import AttributionType, FactCategory, FactRecord, FactScope, SourceRole
from icelake.models.graph import EntityKind, NodeType, RelationEdge
from icelake.ports.store import MemoryStore

type Records = tuple[FactRecord, ...]
type Edges = tuple[RelationEdge, ...]
type Read = Callable[[tuple[str, ...]], Awaitable[Records]]

_WINDOW = 128
_WINDOWS = 16
_SAMPLE = 32
_PREFERRED = (
    FactCategory.INTERESTS,
    FactCategory.PROFESSIONAL,
    FactCategory.GOALS,
    FactCategory.PREFERENCES,
    FactCategory.EXPERIENCES,
)


class CommunityPage(FrozenModel):
    """One page of known accounts. Connections are representative, never exhaustive."""

    profiles: dict[str, Records]
    connections: Edges = ()
    next_cursor: str | None = None


def _owned(fact: FactRecord) -> bool:
    """Legacy citations lack roles. Require an unambiguous author in that case."""
    uid = fact.subject_id
    attr = fact.attribution
    primary = [s for s in fact.citations if s.role is SourceRole.PRIMARY]
    return bool(
        uid
        and fact.scope is FactScope.USER
        and fact.text.strip()
        and attr.type in (AttributionType.SELF, AttributionType.MANUAL)
        and attr.actor_id in (None, uid)
        and attr.speaker_id in (None, uid)
        and fact.citations
        and all(s.author_id == uid and s.message_id for s in primary or fact.citations)
    )


def _highlights(facts: list[FactRecord]) -> Records:
    """Prefer different, well-supported interests and projects over repeated anecdotes."""
    unique: dict[str, FactRecord] = {}
    for f in sorted(
        facts,
        key=lambda f: (
            f.category not in _PREFERRED,
            bool(f.related_user_ids),
            -f.confidence,
            -f.strength,
        ),
    ):
        unique.setdefault(" ".join(f.text.casefold().split()), f)
    first: dict[FactCategory, FactRecord] = {}
    for f in unique.values():
        first.setdefault(f.category, f)
    representatives = list(first.values())
    representatives.extend(f for f in unique.values() if first[f.category] is not f)
    return tuple(representatives[:3])


@dataclass(slots=True)
class CommunityReader:
    """Per-query projections over the same authorized records used for profile reads."""

    store: MemoryStore
    guild_id: str
    read: Read
    topics: TopicCatalog

    async def page(self, limit: int, cursor: str | None) -> CommunityPage:
        """Seek past a member only after finding proof or exhausting that account."""
        before = (cursor, "") if cursor else None
        groups: dict[str, list[FactRecord]] = {}
        more = False
        for _ in range(_WINDOWS):
            keys = await self.store.member_fact_keys(self.guild_id, before=before, limit=_WINDOW)
            if not keys:
                break
            visible = {f.id: f for f in await self.read(tuple(fid for _, fid in keys))}
            for uid, fid in keys:
                f = visible.get(fid)
                if not f or f.subject_id != uid or not _owned(f):
                    continue
                if uid not in groups and len(groups) == limit:
                    more = True
                    break
                sample = groups.setdefault(uid, [])
                if len(sample) < _SAMPLE:
                    sample.append(f)
            if more or len(keys) < _WINDOW:
                break
            uid, fid = keys[-1]
            before = (uid, "") if len(groups.get(uid, ())) >= _SAMPLE else (uid, fid)
        else:
            if not groups:
                raise StorageUnavailableError("Community scan incomplete")
            more = True
        profiles = {uid: _highlights(facts) for uid, facts in groups.items()}
        return CommunityPage(
            profiles=profiles,
            connections=await self._connections(tuple(profiles)) if len(profiles) > 1 else (),
            next_cursor=next(reversed(profiles)) if more else None,
        )

    async def _connections(self, members: tuple[str, ...]) -> Edges:
        # A narrow neighbor view can be dominated by unavailable evidence and
        # one-person topics. Intersect before spending the separate proof budget.
        raw = await self.store.incident_edges_many(
            self.guild_id,
            tuple((NodeType.USER, uid) for uid in members),
            limit_per_node=min(512, 4096 // len(members)),
        )
        slugs = tuple(
            dict.fromkeys(
                key
                for edge in raw
                for kind, key in ((edge.src_type, edge.src_id), (edge.dst_type, edge.dst_id))
                if kind is NodeType.ENTITY
            )
        )
        linked: dict[str, str] = {}
        topics: set[str] = set()
        for batch in batched(slugs, 512):
            for entity in await self.store.get_entities(self.guild_id, batch):
                if entity.linked_user_id:
                    linked[entity.slug] = entity.linked_user_id
                elif entity.kind is not EntityKind.PERSON:
                    topics.add(entity.slug)
        candidates = _candidates(collapse_edges(raw, linked), members, topics, self.topics)
        ids = tuple(dict.fromkeys(fid for e in candidates for fid in e.evidence_fact_ids))
        proof: dict[str, FactRecord] = {}
        for chunk in batched(ids[:1024], _WINDOW):
            proof.update((f.id, f) for f in await self.read(chunk) if f.citations)
        return _select(candidates, proof)


def _candidates(
    edges: Edges, members: tuple[str, ...], topics: set[str], catalog: TopicCatalog
) -> Edges:
    """Reserve proof reads for pairs, then topics touching at least two distinct accounts."""
    candidates = []
    groups: dict[str, list[RelationEdge]] = defaultdict(list)
    for edge in edges:
        if edge.src_type is not NodeType.USER or edge.src_id not in members:
            continue
        if not edge.evidence_fact_ids or not edge.verb.strip():
            continue
        if edge.dst_type is NodeType.USER:
            if edge.dst_id in members and edge.src_id != edge.dst_id:
                candidates.append(edge)
        elif edge.dst_id in topics and overview_verb(edge.verb):
            slug = catalog.canonical(edge.dst_id)
            groups[slug].append(edge.model_copy(update={"dst_id": slug}))
    for group in groups.values():
        if len({e.src_id for e in group}) > 1:
            candidates.extend(group)
    return tuple(candidates)


def _supported(edge: RelationEdge, proof: dict[str, FactRecord]) -> RelationEdge | None:
    """Require all evidence to be visible and place a qualifying source first for links."""
    if not all(fid in proof for fid in edge.evidence_fact_ids):
        return None
    facts = [proof[fid] for fid in edge.evidence_fact_ids]
    if edge.dst_type is NodeType.USER:
        endpoints = {edge.src_id, edge.dst_id}
        matches = [f for f in facts if endpoints.issubset(fact_participants(f))]
    else:
        matches = [f for f in facts if f.subject_id == edge.src_id and _owned(f)]
    if not matches:
        return None
    ids = tuple(dict.fromkeys((matches[0].id, *edge.evidence_fact_ids)))
    return edge.model_copy(
        update={
            "evidence_fact_ids": ids,
            "evidence_versions": tuple((fid, proof[fid].version) for fid in ids),
        }
    )


def _select(edges: Edges, proof: dict[str, FactRecord]) -> Edges:
    """Keep direction and each person's verb. A shared topic need not mean agreement."""
    pairs: dict[frozenset[str], RelationEdge] = {}
    extra: list[RelationEdge] = []
    groups: dict[str, dict[str, RelationEdge]] = defaultdict(dict)
    for e in sorted(edges, key=lambda e: (-e.weight, e.src_id, e.dst_id, e.verb)):
        edge = _supported(e, proof)
        if edge is None:
            continue
        if e.dst_type is NodeType.USER:
            key = frozenset((e.src_id, e.dst_id))
            if key in pairs:
                extra.append(edge)
            else:
                pairs[key] = edge
        else:
            groups[e.dst_id].setdefault(e.src_id, edge)
    shared = [group for group in groups.values() if len(group) > 1]
    shared.sort(key=lambda group: (-len(group), -min(e.weight for e in group.values())))
    direct = (*pairs.values(), *extra)
    return direct[:10] + tuple(e for group in shared[:5] for e in group.values())
