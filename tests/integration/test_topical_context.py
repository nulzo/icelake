"""Conversational context must distinguish a strong prior from a relevant callback."""

from unittest.mock import AsyncMock

import pytest

from icelake import DiscordMemory
from icelake.models.facts import FactRecord, FactScope, SourceRef
from icelake.permissions import Audience
from icelake.ports.store import MemoryStore
from tests.conftest import make_config

ASKER = "100000000000000001"
PEER = "100000000000000002"
ROOM = Audience(channel_id="here", requester_id=ASKER)


def record(uid: str, fid: str, text: str, *, server: bool = False) -> FactRecord:
    return FactRecord(
        id=fid,
        guild_id="g",
        subject_id=None if server else uid,
        text=text,
        text_normalized=text.casefold(),
        scope=FactScope.SERVER if server else FactScope.USER,
        strength=100 if fid != "project" else 1,
        citations=(SourceRef(message_id=fid, author_id=uid, guild_id="g", channel_id="here"),),
    )


@pytest.mark.parametrize("topical", [True, False])
async def test_background_match_and_explicit_history(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, topical: bool
) -> None:
    client = DiscordMemory(
        make_config(retrieval={"prompt_requires_relevance": topical}), store=store
    )
    await client.start()
    try:
        for item in (
            record(ASKER, "laptop", "Uses a laptop"),
            record(ASKER, "project", "Building a telescope"),
            record(PEER, "dinner", "Grilled vegetables"),
            record(PEER, "guild", "Community choir", server=True),
        ):
            await store.insert_fact(item)
        for text in ("unrelated", "", None):
            context = await client.prompt_context(
                guild_id="g",
                asker_id=ASKER,
                audience=ROOM,
                text=text,
                thread_participant_ids=(PEER,),
            )
            assert bool(context.facts) != topical
            assert bool(context.injection_block) != topical
            assert bool(context.citations) != topical
        if topical:
            for query, fid in (
                ("telescope", "project"),
                ("choir", "guild"),
                ("vegetables", "dinner"),
            ):
                context = await client.prompt_context(
                    guild_id="g", asker_id=ASKER, audience=ROOM, text=query, mentioned_ids=(PEER,)
                )
                assert {s.fact.id for s in context.facts} == {fid}
                assert {c.fact_id for c in context.citations} == {fid}
        page = await client.profile_page("g", ASKER, audience=ROOM)
        assert {f.id for f in page.items} == {"laptop", "project"}
    finally:
        with monkeypatch.context() as patch:
            patch.setattr(store, "close", AsyncMock())
            await client.close(drain=False)
