"""Community projections share the same contract on every supported store."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from icelake import DiscordMemory, TopicIntent
from icelake.errors import StorageUnavailableError
from icelake.models.facts import (
    Attribution,
    AttributionType,
    FactCategory,
    FactRecord,
    SourceRef,
    SourceRole,
)
from icelake.models.graph import EntityKind, NodeType, RelationEdge
from icelake.permissions import AccessStatus, Audience, MemoryAccessError
from icelake.ports.store import MemoryStore
from tests.conftest import make_config

ROOM = Audience(channel_id="here", requester_id="reader")


@pytest.fixture
async def client(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[DiscordMemory]:
    config = make_config(retrieval={"topics": {"groups": [["Space Game", "SG"]]}})
    memory = DiscordMemory(config, store=store)
    await memory.start()
    try:
        yield memory
    finally:
        with monkeypatch.context() as patch:
            patch.setattr(store, "close", AsyncMock())
            await memory.close(drain=False)


def fact(uid: str, fid: str, room: str = "here") -> FactRecord:
    ref = SourceRef(message_id=fid, author_id=uid, guild_id="g", channel_id=room)
    return FactRecord(
        id=fid, guild_id="g", subject_id=uid, text=f"{uid} plays {fid}", citations=(ref,)
    )


async def test_known_accounts_only(client: DiscordMemory, store: MemoryStore) -> None:
    client.register_bot_id("99")
    await store.set_opt_out("g", "blocked", True)
    for uid in ("99", "blocked", "real"):
        await store.insert_fact(fact(uid, uid))
    for f in (
        fact("private", "1", "elsewhere"),
        fact("author", "2").with_updates(subject_id=None, text="A stranger called someone out"),
        fact("author", "3").with_updates(subject_id="stranger"),
        fact("old", "4").with_updates(expires_at=datetime(2000, 1, 1, tzinfo=UTC)),
        fact("edited", "5").with_updates(superseded_by_id="new"),
        fact("agent", "6").with_updates(attribution=Attribution(type=AttributionType.AGENT)),
        fact("other", "7").with_updates(guild_id="different"),
        fact("empty", "8").with_updates(citations=()),
        fact("future", "9").with_updates(valid_from=datetime(2099, 1, 1, tzinfo=UTC)),
        fact("wrong", "10").with_updates(attribution=Attribution(speaker_id="someone")),
    ):
        await store.insert_fact(f)
    await store.upsert_entity("g", "stranger", "Stranger", EntityKind.PERSON)
    page = await client.community_page("g", audience=ROOM)
    assert list(page.profiles) == ["real"]
    assert not page.connections and not page.next_cursor
    assert not (await client.community_page("empty", audience=ROOM)).profiles
    with pytest.raises(ValueError):
        await client.community_page("g", audience=ROOM, limit=21)


async def test_paging_past_prolific_and_restricted_accounts(
    client: DiscordMemory, store: MemoryStore
) -> None:
    for i in range(260):
        await store.insert_fact(fact("z", f"z{i:03}"))
        await store.insert_fact(fact("y", f"y{i:03}", "private"))
    for uid in "yba":
        await store.insert_fact(fact(uid, "0" + uid))
    page = await client.community_page("g", audience=ROOM, limit=2)
    assert list(page.profiles) == ["z", "y"] and page.next_cursor == "y"
    assert len(page.profiles["z"]) == 3
    await store.set_opt_out("g", "y", True)
    tail = await client.community_page("g", audience=ROOM, cursor=page.next_cursor, limit=2)
    assert list(tail.profiles) == ["b", "a"] and tail.next_cursor is None


async def test_highlights_and_reply_authorship(client: DiscordMemory, store: MemoryStore) -> None:
    primary = fact("a", "one").citations[0].model_copy(update={"role": SourceRole.PRIMARY})
    parent = fact("b", "parent").citations[0]
    await store.insert_fact(
        fact("a", "1").with_updates(
            text="Likes pottery", category=FactCategory.INTERESTS, citations=(primary, parent)
        )
    )
    await store.insert_fact(fact("b", "2").with_updates(citations=(primary, parent)))
    for i in "3456":
        await store.insert_fact(fact("a", i).with_updates(text="I build bridges"))
    page = await client.community_page("g", audience=ROOM)
    assert list(page.profiles) == ["a"]
    assert [f.text for f in page.profiles["a"]] == ["Likes pottery", "I build bridges"]


async def connect(store: MemoryStore, uid: str, slug: str, verb: str, *evidence: str) -> None:
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_type=NodeType.USER,
            src_id=uid,
            dst_type=NodeType.ENTITY,
            dst_id=slug,
            verb=verb,
            evidence_fact_ids=evidence,
            weight=1,
        )
    )


async def test_typed_overlap_direct_twins_and_hidden_proof(
    client: DiscordMemory, store: MemoryStore
) -> None:
    for slug in ("space-game", "sg", "hidden"):
        await store.upsert_entity("g", slug, slug, EntityKind.CONCEPT)
    for slug in ("bea", "stranger"):
        await store.upsert_entity("g", slug, slug, EntityKind.PERSON)
    await store.link_entity_to_user("g", "bea", "b")
    await store.insert_fact(fact("a", "a").with_updates(related_user_ids=("b",)))
    await store.insert_fact(fact("b", "b"))
    await store.insert_fact(fact("b", "secret", "private"))
    await connect(store, "a", "bea", "collaborates_with", "a")
    await connect(store, "a", "sg", "plays", "b", "a")
    await connect(store, "b", "space-game", "dislikes", "b")
    for uid in "ab":
        await connect(store, uid, "stranger", "likes", uid)
    await connect(store, "a", "hidden", "likes", "a")
    await connect(store, "b", "hidden", "likes", "b", "secret")
    page = await client.community_page("g", audience=ROOM)
    assert {(e.src_id, e.verb, e.dst_id) for e in page.connections} == {
        ("a", "collaborates_with", "b"),
        ("a", "plays", "space-game"),
        ("b", "dislikes", "space-game"),
    }
    assert all(e.evidence_versions[0] == (e.src_id, 1) for e in page.connections)
    plays = next(e for e in page.connections if e.verb == "plays")
    assert plays.evidence_fact_ids == ("a", "b")
    await store.set_opt_out("g", "b", True)
    assert not (await client.community_page("g", audience=ROOM)).profiles


async def test_fail_closed(
    client: DiscordMemory, store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store.insert_fact(fact("a", "one"))
    with monkeypatch.context() as patch:
        patch.setattr(
            client,
            "visible_facts",
            AsyncMock(side_effect=MemoryAccessError(AccessStatus.UNAVAILABLE)),
        )
        with pytest.raises(MemoryAccessError):
            await client.community_page("g", audience=ROOM)
    monkeypatch.setattr("icelake.graph.community._WINDOWS", 1)
    monkeypatch.setattr("icelake.graph.community._WINDOW", 1)
    await store.set_opt_out("g", "a", True)
    with pytest.raises(StorageUnavailableError, match="incomplete"):
        await client.community_page("g", audience=ROOM)


async def test_busy_neighbor_cannot_consume_the_entire_batch(store: MemoryStore) -> None:
    for index in range(12):
        await store.upsert_relation(
            RelationEdge(
                guild_id="g",
                src_type=NodeType.USER,
                src_id="busy",
                dst_type=NodeType.ENTITY,
                dst_id=f"other{index}",
                verb="plays",
                weight=5,
            )
        )
    await connect(store, "quiet", "chess", "plays", "chess")
    await connect(store, "another", "music", "likes", "music")
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_type=NodeType.USER,
            src_id="quiet",
            dst_type=NodeType.USER,
            dst_id="other",
            verb="knows",
            weight=2,
        )
    )
    refs = (
        (NodeType.USER, "busy"),
        (NodeType.USER, "quiet"),
        (NodeType.USER, "other"),
        (NodeType.ENTITY, "music"),
    )
    hits = await store.incident_edges_many("g", refs, limit_per_node=2)
    assert [(e.src_id, e.dst_id) for e in hits] == [
        ("busy", "other0"),
        ("busy", "other1"),
        ("quiet", "other"),
        ("another", "music"),
        ("quiet", "chess"),
    ]


async def test_low_ranked_direct_and_shared_evidence_survive_busy_histories(
    client: DiscordMemory, store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store.insert_fact(fact("a", "a").with_updates(related_user_ids=("b",)))
    await store.insert_fact(fact("b", "b"))
    await store.insert_fact(fact("c", "c"))
    await store.upsert_entity("g", "bridge", "Bridge", EntityKind.CONCEPT)
    for i in range(260):
        await store.upsert_relation(
            RelationEdge(
                guild_id="g",
                src_type=NodeType.USER,
                src_id="a",
                dst_type=NodeType.ENTITY,
                dst_id=f"solo-{i}",
                verb="uses",
                weight=9,
                evidence_fact_ids=(f"old-{i}",),
            )
        )
    await store.upsert_relation(
        RelationEdge(
            guild_id="g",
            src_type=NodeType.USER,
            src_id="a",
            dst_type=NodeType.USER,
            dst_id="b",
            verb="collaborates_with",
            evidence_fact_ids=("a",),
        )
    )
    await connect(store, "a", "bridge", "works_on", "a")
    await connect(store, "b", "bridge", "is_interested_in", "b")
    await connect(store, "c", "bridge", "discusses", "c")
    await store.upsert_entity("g", "solo-1", "Solo", EntityKind.CONCEPT)
    read = AsyncMock(wraps=store.get_facts)
    monkeypatch.setattr(store, "get_facts", read)
    page = await client.community_page("g", audience=ROOM)
    assert {(e.src_id, e.verb, e.dst_id) for e in page.connections} == {
        ("a", "collaborates_with", "b"),
        ("a", "works_on", "bridge"),
        ("b", "is_interested_in", "bridge"),
        ("c", "discusses", "bridge"),
    }
    assert {fid for call in read.await_args_list for fid in call.args[1]} == {"a", "b", "c"}
    graph = client.graph.for_audience(ROOM)
    for intent, user in (
        (TopicIntent.WORKS_ON, "a"),
        (TopicIntent.INTERESTED, "b"),
        (TopicIntent.DISCUSSES, "c"),
    ):
        matches = await graph.users_for_entity("g", "bridge", intent=intent)
        assert [edge.src_id for edge in matches.relations] == [user]
    assert not (await graph.users_for_entity("g", "bridge", intent=TopicIntent.ENJOYS)).relations
