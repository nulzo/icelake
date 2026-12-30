"""Verify that retention, display limits and channel checks work together on every store."""

from datetime import timedelta

import pytest

from icelake.api.groups import GraphApi
from icelake.models.facts import FactHistoryKind, FactRecord, SourceRef
from icelake.models.graph import NodeType, RelationEdge
from icelake.permissions import Audience

HERE = Audience(channel_id="public", requester_id="reader")


def fact(key: str, room: str = "public") -> FactRecord:
    return FactRecord(
        id=key,
        guild_id="g",
        subject_id="alice",
        text="Alice plays piano",
        citations=(SourceRef(guild_id="g", channel_id=room, message_id=key, author_id="alice"),),
    )


def edge(target: str, *ids: str, weight: float = 1) -> RelationEdge:
    return RelationEdge(
        guild_id="g",
        src_type=NodeType.USER,
        src_id="alice",
        verb="plays",
        dst_type=NodeType.ENTITY,
        dst_id=target,
        evidence_fact_ids=ids,
        weight=weight,
    )


@pytest.mark.parametrize("reason", ["expired", "capacity", "retention_floor"])
async def test_retire_records_reason_and_preserves_only_other_proof(store, fixed_clock, reason):
    now = fixed_clock.now()
    old = fact("old").with_updates(
        created_at=now - timedelta(days=365),
        expires_at=now if reason == "expired" else None,
    )
    await store.insert_fact(old)
    await store.insert_fact(fact("new").with_updates(strength=5, created_at=now))
    await store.upsert_relation(edge("piano", "old", "new"))
    await store.upsert_relation(edge("organ", "old"))
    async with store.transaction():
        if reason == "expired":
            count = await store.sweep_expired("g", now)
        elif reason == "capacity":
            count = await store.prune_to_caps("g", max_per_user=1, max_server=1, now=now)
        else:
            count = await store.apply_forgetting("g", now=now, retention_floor=0.9)
    assert count == 1
    history = await store.get_history("g", "old")
    assert history[-1].kind == FactHistoryKind.INVALIDATED
    assert history[-1].detail == reason and history[-1].fact_version == old.version + 1
    (remaining,) = await store.incident_edges("g", (NodeType.USER, "alice"))
    assert remaining.dst_id == "piano" and remaining.evidence_fact_ids == ("new",)
    assert (await store.get_fact("g", "new")).is_active


async def test_strong_hidden_and_stale_edges_do_not_consume_visible_page(store, fixed_clock):
    await store.insert_fact(fact("ok"))
    await store.insert_fact(fact("hidden", "staff"))
    await store.insert_fact(fact("stale").with_updates(valid_until=fixed_clock.now()))
    for n in range(30):
        proof = "stale" if n % 2 else "hidden"
        await store.upsert_relation(edge(f"private-{n}", "ok", proof, weight=100))
    await store.upsert_relation(edge("piano", "ok", weight=3))
    await store.upsert_relation(edge("piano", "ok", weight=2).model_copy(update={"verb": "tunes"}))
    await store.upsert_relation(edge("bob", "ok").model_copy(update={"dst_type": NodeType.USER}))
    graph = GraphApi(store=store, clock=fixed_clock).for_audience(HERE)
    results = await graph.neighbors("g", "alice", depth=1, limit_per_hop=2)
    assert [n.node_id for n in results] == ["bob", "piano"]
    assert all(n.evidence_fact_ids == ("ok",) for n in results)
    assert results[-1].steps[0].verb == "plays"
    (strongest,) = await graph.relations_of("g", "alice", limit=1)
    assert strongest.dst_id == "piano"
