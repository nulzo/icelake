"""Evidence and graph contracts on the same in-memory, SQLite and live Mongo fixtures.

Keep the common revision, withdrawal and relation fixtures with their cross-store
tests so each case exercises the same graph and evidence boundaries.
"""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from icelake import DiscordMemory
from icelake.api.groups import GraphApi
from icelake.api.sources import SourceRevision, invalidate_source
from icelake.errors import StorageUnavailableError
from icelake.graph.discovery import TopicReader
from icelake.graph.topics import TopicCatalog, TopicIntent
from icelake.models.facts import Attribution, AttributionType, FactRecord, SourceRef, SourceRole
from icelake.models.graph import NodeType, Polarity, RelationEdge
from icelake.permissions import Audience
from icelake.ports.clock import FixedClock
from icelake.ports.store import MemoryStore
from icelake.support import Support
from tests.conftest import make_config

NOW = datetime(2026, 1, 1, tzinfo=UTC)
ROOM = Audience(channel_id="public", requester_id="reader")
TOPICS = TopicCatalog(groups=(("Open System", "OpenSys"), ("Space Game V", "SG 5", "Space Game 5")))


def ref(mid: str, user: str = "a", room: str = "public") -> SourceRef:
    return SourceRef(
        message_id=mid,
        channel_id=room,
        guild_id="g",
        author_id=user,
        revision=f"v-{mid}",
        content_snippet="I make my own ceramics.",
    )


async def add(store: MemoryStore, fact: FactRecord, *refs: SourceRef) -> FactRecord:
    updated = await store.reinforce_fact(
        "g",
        fact.id,
        occurrences_delta=1,
        strength=fact.strength + 1,
        last_reinforced_at=NOW + timedelta(days=fact.occurrences),
        expires_at=None,
        tier=fact.tier,
        confidence=fact.confidence,
        extra_citations=refs,
    )
    assert updated
    return updated


async def withdraw(store: MemoryStore, mid: str, *, deleted: bool = True) -> int:
    return await invalidate_source(
        store,
        "g",
        mid,
        SourceRevision(revision="new", changed_at=NOW + timedelta(days=30), deleted=deleted),
    )


async def test_independent_support_refill_and_duplicate_replay(store: MemoryStore) -> None:
    fact = FactRecord(
        id="claim",
        guild_id="g",
        subject_id="a",
        text="A makes ceramics",
        citations=(ref("1"),),
        created_at=NOW,
    )
    await store.insert_fact(fact)
    for i in range(2, 10):
        fact = await add(store, fact, ref(str(i)))
    assert fact.occurrences == 9 and len(fact.citations) == 8
    assert await add(store, fact, ref("1")) == fact
    assert await add(store, fact, ref("9")) == fact
    assert await withdraw(store, "1") == 1  # no longer in the displayed eight
    assert await withdraw(store, "1") == 0
    current = await store.get_fact("g", "claim")
    assert current and current.is_active and current.occurrences == 8 and current.strength == 8
    assert {s.message_id for s in current.citations} == set("23456789")
    for i in range(9, 2, -1):
        assert await withdraw(store, str(i), deleted=False) == 1
    current = await store.get_fact("g", "claim")
    assert current and current.is_active and current.citations == (ref("2"),)
    assert current.last_reinforced_at == NOW + timedelta(days=1)
    assert await withdraw(store, "2") == 1
    current = await store.get_fact("g", "claim")
    assert current and not current.is_active


async def test_conjunctive_sources_withdraw_whole_group_and_rollback(store: MemoryStore) -> None:
    original = (ref("ask", "b"), ref("yes"))
    other = (ref("ask2", "b"), ref("yes2"))
    fact = FactRecord(
        id="claim", guild_id="g", subject_id="a", text="A makes ceramics", citations=original
    )
    await store.insert_fact(fact)
    with pytest.raises(RuntimeError, match="abort"):
        async with store.transaction():
            await add(store, fact, *other)
            raise RuntimeError("abort")
    assert not await store.supports("g", fact.id, limit=8)
    assert await store.get_fact("g", "claim") == fact
    fresh = await add(store, fact, *other)
    assert await add(store, fresh, *reversed(other)) == fresh
    assert await withdraw(store, "ask") == 1
    current = await store.get_fact("g", "claim")
    assert current and current.citations == other
    assert not await store.facts_for_source("g", "yes")
    assert await withdraw(store, "yes2") == 1
    current = await store.get_fact("g", "claim")
    assert current and not current.is_active


async def test_purge_drops_support_snapshots(store: MemoryStore) -> None:
    fact = FactRecord(
        id="claim", guild_id="g", subject_id="a", text="A makes ceramics", citations=(ref("1"),)
    )
    await store.insert_fact(fact)
    await add(store, fact, ref("2"))
    assert len(await store.supports("g", "claim", limit=10)) == 2
    await store.purge_user_data("g", "a", False)
    assert not await store.supports("g", "claim", limit=10)


async def edge(
    store: MemoryStore,
    uid: str,
    slug: str,
    verb: str = "likes",
    *,
    room: str = "public",
    weight: float = 1.0,
    evidence: str = "",
) -> None:
    fid = evidence or f"{uid}-{slug}-{verb}"
    if not evidence:
        await store.insert_fact(
            FactRecord(
                id=fid,
                guild_id="g",
                subject_id=uid,
                text=f"{uid} {verb} {slug}",
                citations=(ref(fid, uid, room),),
            )
        )
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_type=NodeType.USER,
            src_id=uid,
            dst_type=NodeType.ENTITY,
            dst_id=slug,
            verb=verb,
            weight=weight,
            polarity=Polarity.POSITIVE if verb == "likes" else Polarity.NEUTRAL,
            evidence_fact_ids=(fid,),
        )
    )


async def test_shared_topic_behind_two_hundred_ineligible_edges(store: MemoryStore) -> None:
    await edge(store, "a", "opensys")
    await edge(store, "b", "open-system")
    await edge(store, "c", "open-system", "uses")
    await edge(store, "a", "private", room="secret", weight=100)
    for i in range(201):
        await edge(store, "a", f"irrelevant-{i}", weight=20, evidence="a-private-likes")
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_id="b",
            src_type=NodeType.USER,
            dst_id="a",
            dst_type=NodeType.USER,
            verb="taught",
            evidence_fact_ids=("b-open-system-likes",),
        )
    )
    graph = GraphApi(store=store, topics=TOPICS).for_audience(ROOM)
    (direct,) = await graph.between("g", "a", "b")
    assert direct.verb == "taught" and direct.src_id == "b"
    assert direct.evidence_versions == (("b-open-system-likes", 1),)
    for term in ("Open System", "OpenSys"):
        users = await graph.users_for_entity("g", term)
        assert set(users.positive) == {"a", "b"} and users.other == ("c",)
    for people in (("a", "b", "c"), ("c", "b", "a")):
        shared = await graph.shared_n("g", people, limit=1)
        assert [[(e.src_id, e.dst_id) for e in group] for group in shared] == [
            [(uid, "open-system")] for uid in people
        ]
        assert not any(await graph.shared_n("g", people, intent=TopicIntent.ENJOYS))
    # Removing an equivalence is reversible and doesn't rewrite stored evidence.
    assert not any(await GraphApi(store=store).for_audience(ROOM).shared_n("g", ("a", "b")))


async def test_predicates_and_candidate_refill(store: MemoryStore) -> None:
    for uid, verb in (
        ("a", "makes"),
        ("b", "enjoys"),
        ("c", "stopped"),
        ("d", "discusses"),
        ("e", "does_not_own"),
        ("f", "invented"),
        ("g", "owns"),
    ):
        await edge(store, uid, "ceramics", verb)
    await edge(store, "aa", "ceramics", "makes", room="secret", weight=10)
    graph = GraphApi(store=store).for_audience(ROOM)
    for intent, uid in [
        (TopicIntent.MAKES, "a"),
        (TopicIntent.ENJOYS, "b"),
        (TopicIntent.FORMER, "c"),
        (TopicIntent.DISCUSSES, "d"),
        (TopicIntent.OWNS, "g"),
    ]:
        result = await graph.users_for_entity("g", "ceramics", intent=intent, limit=1)
        assert [e.src_id for e in result.relations] == [uid]
        assert not result.mentioned
    assert not (await graph.users_for_entity("g", "ceramics", intent=TopicIntent.PLANS)).relations
    await store.set_opt_out("g", "a", True)
    assert not (await graph.users_for_entity("g", "ceramics", intent=TopicIntent.MAKES)).relations


async def test_over_budget_never_returns_false_absence(store: MemoryStore) -> None:
    await edge(store, "a", "opensys")

    async def verify(edges: tuple[RelationEdge, ...]) -> tuple[RelationEdge, ...]:
        return edges

    reader = TopicReader(store, "g", {}, TOPICS, verify, remaining=0)
    with pytest.raises(StorageUnavailableError):
        await reader.members("opensys", TopicIntent.ANY, 10)


def test_ambiguous_configuration_rejected() -> None:
    with pytest.raises(ValidationError):
        TopicCatalog(groups=(("Title One", "T1"), ("title-one", "Something else")))
    with pytest.raises(ValidationError):
        TopicCatalog(groups=(("!", "?"),))
    with pytest.raises(ValidationError):
        TopicCatalog(groups=(("Game V", "Game 5", "Game-5"),))
    with pytest.raises(ValidationError):
        Support(refs=(), observed_at=NOW, confidence=1.0)


def turn(uid: str, mid: str, hours: float) -> SourceRef:
    return ref(mid, uid).model_copy(
        update={"created_at": NOW - timedelta(hours=hours), "role": SourceRole.PRIMARY}
    )


async def test_recurring_discussion_needs_distinct_episodes_for_each_person(
    store: MemoryStore,
) -> None:
    clock = FixedClock(NOW)
    graph = GraphApi(store=store, topics=TOPICS, clock=clock).for_audience(ROOM)
    for uid in ("a", "b"):
        refs = (turn(uid, uid + "1", 75),)
        fact = FactRecord(
            id=uid, guild_id="g", subject_id=uid, text="Discusses OpenSys", citations=refs
        )
        await store.insert_fact(fact)
        await edge(store, uid, "opensys", "discusses", evidence=uid)
        for i, hours in enumerate((48, 47.8, 2400)):
            fact = await add(store, fact, turn(uid, uid + "msg" + str(i), hours))
        assert (
            uid
            not in (
                await graph.users_for_entity("g", "OpenSys", intent=TopicIntent.RECURRING)
            ).other
        )
        other = FactRecord(
            id=uid + "v",
            guild_id="g",
            subject_id=uid,
            text="Discusses Open System",
            citations=(turn(uid, uid + "3", 2),),
        )
        await store.insert_fact(other)
        await edge(store, uid, "open-system", "talks_about", evidence=other.id)
    audience = await graph.users_for_entity("g", "OpenSys", intent=TopicIntent.RECURRING)
    assert set(audience.other) == {"a", "b"} and not audience.positive
    assert not (await graph.users_for_entity("g", "OpenSys", intent=TopicIntent.ENJOYS)).relations
    assert all(await graph.shared_n("g", ("a", "b"), intent=TopicIntent.RECURRING))
    await withdraw(store, "b3")
    assert not any(await graph.shared_n("g", ("a", "b"), intent=TopicIntent.RECURRING))
    assert (await graph.users_for_entity("g", "OpenSys", intent=TopicIntent.RECURRING)).other == (
        "a",
    )
    clock.advance(90 * 86400)
    assert not (
        await graph.users_for_entity("g", "OpenSys", intent=TopicIntent.RECURRING)
    ).relations


async def test_experience_needs_first_hand_evidence_without_assuming_current_use(
    store: MemoryStore,
) -> None:
    graph = GraphApi(store=store, clock=FixedClock(NOW)).for_audience(ROOM)
    for person, speaker in [("a", "a"), ("b", "c")]:
        attribution = (
            Attribution(type=AttributionType.THIRD_PARTY, speaker_id=speaker)
            if person != speaker
            else Attribution()
        )
        fact = FactRecord(
            id=person,
            guild_id="g",
            subject_id=person,
            text="Has repaired a press",
            attribution=attribution,
            citations=(turn(speaker, person, 24),),
        )
        await store.insert_fact(fact)
        await edge(store, person, "press", "has_repaired", evidence=person)
    assert (await graph.users_for_entity("g", "press", intent=TopicIntent.EXPERIENCE)).other == (
        "a",
    )
    assert not (await graph.users_for_entity("g", "press", intent=TopicIntent.USES)).relations


async def test_profile_pages_refill_and_cursor_survives_removal(
    store: MemoryStore, monkeypatch
) -> None:
    from unittest.mock import AsyncMock

    memory = DiscordMemory(make_config(), store=store)
    await memory.start()
    try:
        for i in range(505):
            fid = f"{i:04}"
            room = "secret" if 1 < i < 503 else "public"
            await store.insert_fact(
                FactRecord(
                    id=fid,
                    guild_id="g",
                    subject_id="a",
                    text="profile row",
                    citations=(ref(fid, "a", room),),
                )
            )
        await edge(store, "b", "opensys")
        page = await memory.profile_page("g", "a", limit=2, audience=ROOM)
        assert [f.id for f in page.items] == ["0504", "0503"]
        assert page.next_cursor == "0503"
        await withdraw(store, "0503")
        tail = await memory.profile_page("g", "a", limit=2, audience=ROOM, cursor=page.next_cursor)
        assert [f.id for f in tail.items] == ["0001", "0000"]
        assert tail.next_cursor is None
        await store.set_opt_out("g", "a", True)
        assert not (await memory.profile_page("g", "a", limit=2, audience=ROOM)).items
    finally:
        with monkeypatch.context() as patch:
            patch.setattr(store, "close", AsyncMock())
            await memory.close(drain=False)


async def test_person_and_topic_with_same_id_do_not_overwrite_each_other(
    store: MemoryStore,
) -> None:
    await edge(store, "a", "b")
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_type=NodeType.USER,
            src_id="a",
            dst_type=NodeType.USER,
            dst_id="b",
            verb="likes",
            polarity=Polarity.POSITIVE,
            evidence_fact_ids=("a-b-likes",),
        )
    )
    graph = GraphApi(store=store).for_audience(ROOM)
    (direct,) = await graph.between("g", "a", "b")
    assert direct.dst_type == NodeType.USER
    assert (await graph.users_for_entity("g", "b")).positive == ("a",)
