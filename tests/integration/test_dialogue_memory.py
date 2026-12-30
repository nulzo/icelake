"""Evidence, identities and thread context from observation to graph reads."""

from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from icelake import DiscordMemory, MessageEvent, RecallQuery, SubjectNotAllowedError
from icelake.models.facts import SourceRole
from icelake.models.graph import EntityKind, NodeType
from icelake.models.operations import ProposedEntity, ProposedRelation
from icelake.models.retrieval import ChannelName
from icelake.retrieval.channels import entity_channel
from tests.conftest import ScriptedLLM, extraction_response, make_config

ALICE = "100000000000000001"
BOB = "200000000000000002"
CY = "300000000000000003"
GUILD = "500000000000000001"


def reply(parent: MessageEvent, message: MessageEvent) -> MessageEvent:
    return message.model_copy(update={"reply_to_message_id": parent.message_id})


def proposal(text: str, index: int = 1, subject: str = "p0") -> dict[str, object]:
    return {"subject_token": subject, "text": text, "source_message_indexes": [index]}


async def test_short_reply_is_grounded_in_both_turns(
    store, fixed_clock, event_factory, monkeypatch
):
    llm = ScriptedLLM({"extraction": extraction_response([])})
    memory = DiscordMemory(make_config(), store=store, llm=llm, clock=fixed_clock)
    await memory.start()
    parent = event_factory(content="Do you make linocuts every week too?")
    await memory.observe(parent)
    await memory.flush()
    llm.responses["extraction"] = extraction_response([proposal("Bob makes linocuts weekly")])
    child = reply(parent, event_factory(author_id=BOB, display_name="Bob", content="Yes"))
    await memory.observe(child)
    await memory.flush()
    prompt = next(c for c in reversed(llm.calls) if c.purpose == "extraction").messages[-1].content
    assert "[msg:1] p0: Yes" in prompt and f'p1: "{parent.content}"' in prompt
    assert ALICE not in prompt and BOB not in prompt
    facts = await memory.facts.list_for_subject(GUILD, BOB)
    assert len(facts.items) == 1
    assert [c.message_id for c in facts.items[0].citations] == [parent.message_id, child.message_id]
    assert facts.items[0].citations[-1].role is SourceRole.PRIMARY
    assert facts.items[0].citations[-1].reply_to_message_id == parent.message_id
    assert not (await memory.facts.list_for_subject(GUILD, ALICE)).items
    assert await memory.delete_source(GUILD, parent.message_id) == 1
    assert not (await memory.facts.list_for_subject(GUILD, BOB)).items
    # The store fixture owns closing the client after it has dropped the test database.
    with monkeypatch.context() as patch:
        patch.setattr(store, "close", AsyncMock())
        await memory.close(drain=False)


@pytest.mark.parametrize("reason", ["room", "thread", "guild", "deleted", "optout", "late_edit"])
async def test_unavailable_parent_cannot_supply_a_short_reply(
    reason, event_factory, make_client, fixed_clock
):
    llm = ScriptedLLM({"extraction": extraction_response([])})
    client, _ = make_client(llm=llm)
    await client.start()
    parent = event_factory(content="Confidential project details that must not be included")
    child = reply(parent, event_factory(author_id=BOB, content="Me too"))
    if reason in {"room", "thread", "guild"}:
        key = {"room": "channel_id", "thread": "thread_parent_id", "guild": "guild_id"}[reason]
        child = child.model_copy(update={key: "elsewhere"})
    await client.observe(parent)
    await client.flush()
    if reason == "deleted":
        await client.delete_source(GUILD, parent.message_id)
    if reason == "optout":
        await client.admin.set_opt_out(GUILD, ALICE, True)
    if reason == "late_edit":
        await client.observe(
            parent.model_copy(
                update={"edited": True, "edited_at": fixed_clock.now() + timedelta(seconds=1)}
            )
        )
        await client.flush()
    llm.calls.clear()
    await client.observe(child)
    await client.flush()
    assert not llm.calls


@pytest.mark.parametrize("revoked", [True, False])
async def test_reply_chain_keeps_the_last_speaker_and_all_dependencies(
    make_client, event_factory, revoked
):
    llm = ScriptedLLM({"extraction": extraction_response([])})
    memory, _ = make_client(llm=llm)
    await memory.start()
    start = event_factory(content="I grind my own telescope mirrors by hand")
    question = reply(start, event_factory(author_id=BOB, display_name="Bob", content="Every year?"))
    answer = reply(question, event_factory(content="Yes, every winter"))
    final = reply(answer, event_factory(author_id=CY, display_name="Cy", content="Me too"))
    for turn in (start, question, answer):
        await memory.observe(turn)
        await memory.flush()
    if revoked:
        await memory.admin.set_opt_out(GUILD, BOB, True)
    llm.calls.clear()
    llm.responses["extraction"] = extraction_response(
        [proposal("Cy grinds telescope mirrors each winter")]
    )
    await memory.observe(final)
    await memory.flush()
    if revoked:
        assert not llm.calls
        return
    prompt = llm.calls[0].messages[-1].content
    assert "[msg:1] p0: Me too" in prompt and prompt.count("reply context only") == 3
    assert (
        prompt.index(start.content) < prompt.index(question.content) < prompt.index(answer.content)
    )
    (fact,) = (await memory.facts.list_for_subject(GUILD, CY)).items
    assert [r.author_id for r in fact.citations] == [ALICE, BOB, ALICE, CY]
    assert [r.role for r in fact.citations] == [SourceRole.SUPPORTING] * 3 + [SourceRole.PRIMARY]
    assert not (await memory.facts.list_for_subject(GUILD, ALICE)).items
    assert await memory.delete_source(GUILD, question.message_id) == 1
    assert not (await memory.facts.list_for_subject(GUILD, CY)).items


async def test_claim_local_participants_and_subject_validation(make_client, event_factory):
    llm = ScriptedLLM(
        {
            "extraction": extraction_response(
                [proposal("Alice likes tea"), proposal("Bob likes tea", subject="p1")]
            )
        }
    )
    memory, _ = make_client(llm=llm)
    await memory.start()
    await memory.observe(event_factory(content="I really like making green tea every morning"))
    await memory.observe(
        event_factory(content=f"Thanks for the directions <@{BOB}>", mentions=(BOB,))
    )
    await memory.flush()
    assert BOB not in llm.calls[0].messages[-1].content
    assert not (await memory.facts.list_for_subject(GUILD, BOB)).items
    await memory.admin.set_opt_out(GUILD, BOB, True)
    (tea,) = (await memory.facts.list_for_subject(GUILD, ALICE)).items
    assert not tea.related_user_ids
    assert len(tea.citations) == 1


async def test_inbound_graph_paths_keep_direction_and_each_source(make_client, event_factory):
    llm = ScriptedLLM(
        {
            "extraction": extraction_response(
                [
                    {
                        **proposal("p0 taught p1 how to repair a recorder"),
                        "relations": [{"from_token": "p0", "to_token": "p1", "verb": "taught"}],
                    }
                ]
            )
        }
    )
    memory, _ = make_client(llm=llm)
    await memory.start()
    for author, student in [(ALICE, BOB), (BOB, CY)]:
        await memory.observe(
            event_factory(
                author_id=author,
                mentions=(student,),
                content=f"I taught <@{student}> how to repair a recorder",
            )
        )
        await memory.flush()
    neighbors = await memory.graph.neighbors(GUILD, CY)
    first = next(item for item in neighbors if item.node_id == ALICE)
    assert [(step.src_id, step.dst_id) for step in first.steps] == [(BOB, CY), (ALICE, BOB)]
    assert len(first.evidence_fact_ids) == 2
    assert all(item.node_id != CY for item in neighbors)


async def test_shared_interests_require_compatible_stances(make_client):
    memory, _ = make_client(llm=False)
    await memory.start()
    for uid, verb in ((ALICE, "likes"), (BOB, "dislikes"), (CY, "loves")):
        await memory.facts.remember(
            guild_id=GUILD,
            subject_id=uid,
            text=f"This person {verb} linocut printing",
            entities=(ProposedEntity(name="Linocut"),),
            relations=(ProposedRelation(verb=verb, from_token=uid, to_entity="Linocut"),),
        )
    (similar,) = await memory.graph.similar_users(GUILD, ALICE)
    assert (similar.user_id, similar.score) == (CY, 1.0)
    assert not await memory.graph.similar_users(GUILD, BOB)


async def test_opted_out_context_does_not_discard_an_independent_claim(make_client, event_factory):
    llm = ScriptedLLM({"extraction": extraction_response([])})
    memory, _ = make_client(llm=llm)
    await memory.start()
    parent = event_factory(content="I make my own easels every summer")
    await memory.observe(parent)
    await memory.flush()
    await memory.admin.set_opt_out(GUILD, ALICE, True)
    llm.responses["extraction"] = extraction_response([proposal("Bob collects fountain pens")])
    await memory.observe(reply(parent, event_factory(author_id=BOB, content="Me too")))
    await memory.observe(event_factory(author_id=BOB, content="I collect fountain pens from Italy"))
    await memory.flush()
    prompt = llm.calls[-1].messages[-1].content
    assert "easels" not in prompt and "fountain pens" in prompt
    (pens,) = (await memory.facts.list_for_subject(GUILD, BOB)).items
    assert len(pens.citations) == 1 and "Italy" in pens.citations[0].content_snippet


async def test_manual_relationship_targets_are_governed_and_distinct(make_client):
    memory, _ = make_client(llm=False)
    await memory.start()

    async def teach(student):
        return await memory.facts.remember(
            guild_id=GUILD,
            subject_id=ALICE,
            text="Alice taught a weekend workshop",
            relations=(ProposedRelation(verb="taught", from_token=ALICE, to_token=student),),
        )

    first, second = await teach(BOB), await teach(CY)
    assert first.id != second.id
    assert first.related_user_ids == (BOB,)
    assert await memory.graph.between(GUILD, ALICE, BOB)
    await memory.admin.set_opt_out(GUILD, BOB, True)
    assert not await memory.graph.between(GUILD, ALICE, BOB)
    assert await memory.graph.between(GUILD, ALICE, CY)
    with pytest.raises(SubjectNotAllowedError):
        await teach(BOB)


async def test_multiword_entity_lookup_uses_two_batched_reads(store, monkeypatch):
    await store.upsert_entity(
        GUILD, "board-games", "board games", EntityKind.CONCEPT, aliases=("board games",)
    )
    await store.upsert_entity(GUILD, "games", "games", EntityKind.CONCEPT, aliases=("games",))
    await store.upsert_entity(GUILD, "tea", "tea", EntityKind.CONCEPT, aliases=("tea",))
    await store.upsert_entity("other", "unrelated", "games", EntityKind.CONCEPT, aliases=("games",))
    aliases = AsyncMock(wraps=store.resolve_entity_aliases)
    links = AsyncMock(wraps=store.links_for_nodes)
    monkeypatch.setattr(store, "resolve_entity_aliases", aliases)
    monkeypatch.setattr(store, "links_for_nodes", links)
    await entity_channel(
        store=store,
        guild_id=GUILD,
        query_text="Anyone for board games and tea? More tea?",
        limit=10,
    )
    aliases.assert_awaited_once()
    links.assert_awaited_once_with(
        GUILD, ((NodeType.ENTITY, "board-games"), (NodeType.ENTITY, "tea")), limit_per_node=10
    )


async def test_place_and_account_have_distinct_endpoints(make_client):
    memory, _ = make_client(llm=False)
    await memory.start()
    await memory.identity.register_alias(GUILD, BOB, "Paris")
    await memory.facts.remember(
        guild_id=GUILD,
        subject_id=ALICE,
        text="Alice visited Paris",
        entities=(ProposedEntity(name="Paris", kind=EntityKind.PLACE),),
        relations=(ProposedRelation(verb="visited", from_token=ALICE, to_entity="Paris"),),
    )
    (edge,) = await memory.graph.relations_of(GUILD, ALICE)
    assert edge.dst_type == NodeType.ENTITY
    unrelated = await memory.recall(
        RecallQuery(
            guild_id=GUILD,
            subject_ids=(CY,),
            text="Paris",
            channels=frozenset({ChannelName.ENTITY}),
        )
    )
    assert not unrelated.facts
