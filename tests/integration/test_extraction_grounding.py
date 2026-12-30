"""Regression cases for wrong speakers, reused claims and invented graph endpoints."""

import json

import pytest

from icelake.errors import StructuredOutputError
from icelake.ingest.dialogue import Dialogue
from icelake.ingest.grounding import bind_candidate
from icelake.ingest.roster import Roster
from icelake.models.graph import EntityKind, NodeType
from icelake.models.identity import AliasSource
from icelake.models.operations import ProposedEntity, ProposedFact, ProposedRelation
from icelake.permissions import Audience, MemoryAccessError
from icelake.ports.citations import CitationCandidate
from icelake.ports.queue import StoredMessage
from tests.conftest import ScriptedLLM, extraction_response
from tests.integration.test_dialogue_memory import ALICE, BOB, CY, GUILD, proposal


async def test_separate_checks_use_only_each_candidates_sources(make_client, event_factory):
    def judge(request):
        checks = [json.loads(row) for row in request.messages[-1].content.splitlines()]
        assert [c["id"] for c in checks] == [0, 1, 2, 3]
        assert "raccoon" not in checks[0]["evidence"]
        assert "raccoon" in checks[-1]["evidence"] and "lamp" not in checks[-1]["evidence"]
        assert "is_considering" in checks[1]["claim"]
        return '{"supported_ids":[0,1,99]}'

    rows = [
        {
            **proposal("p0 is considering buying a lamp"),
            "relations": [
                {"from_token": "p0", "verb": "plans_to_buy", "to_entity": "lamp"},
                {"from_token": "p0", "verb": "likes", "to_entity": "games"},
            ],
        },
        proposal("p0 was banned from a server", 2),
    ]
    client, _ = make_client(
        llm=ScriptedLLM(
            {
                "extraction": extraction_response(rows),
                "citation": judge,
            }
        )
    )
    await client.start()
    first = event_factory(content="I am thinking of getting a lamp for my desk")
    await client.observe(first)
    await client.observe(event_factory(content="They caught the raccoon outside my house"))
    await client.flush()
    (fact,) = (await client.facts.list_for_subject(GUILD, ALICE)).items
    assert [s.message_id for s in fact.citations] == [first.message_id]
    (edge,) = await client.graph.relations_of(GUILD, ALICE)
    assert edge.verb == "is_considering" and edge.dst_id == "lamp"
    assert edge.evidence_fact_ids == (fact.id,)


@pytest.mark.parametrize("response", ["{}", "nonsense"])
async def test_malformed_verdict_is_not_a_negative_decision(make_client, response):
    client, _ = make_client(llm=ScriptedLLM({"citation": response}))
    verifier = client.citation_verifier(guild_id=GUILD)
    with pytest.raises(StructuredOutputError):
        await verifier.verify((CitationCandidate(id=0, claim="test", evidence="test"),))


async def test_rejected_claim_cannot_seed_graph_even_if_verb_passes(make_client, event_factory):
    rows = [
        {
            **proposal("p0 owns a violin"),
            "relations": [{"from_token": "p0", "to_entity": "violin", "verb": "owns"}],
        }
    ]
    client, _ = make_client(
        llm=ScriptedLLM(
            {
                "extraction": extraction_response(rows),
                "citation": '{"supported_ids":[1]}',
            }
        )
    )
    await client.start()
    await client.observe(event_factory(content="My neighbour plays the violin every night"))
    await client.flush()
    assert not (await client.facts.list_for_subject(GUILD, ALICE)).items
    assert not await client.graph.relations_of(GUILD, ALICE)


def test_report_requires_cited_identity_and_direction(fixed_clock):
    roster = Roster()
    for uid, name in ((ALICE, "Ari"), (BOB, "Bea"), (CY, "Cy")):
        roster.add(uid, name)
    msg = StoredMessage(
        message_id="1",
        guild_id=GUILD,
        author_id=ALICE,
        subject_key=ALICE,
        content=f"<@!{BOB}> hates polenta",
        mention_ids=(BOB,),
        created_at=fixed_clock.now(),
    )
    other = msg.model_copy(
        update={"message_id": "2", "author_id": CY, "content": "ok", "mention_ids": ()}
    )
    dialogue = Dialogue((msg, other), {})
    fact = ProposedFact(
        subject_token="p1",
        speaker_token="p0",
        text="p0 reports that p1 hates polenta",
        source_message_indexes=(1,),
        relations=(
            ProposedRelation(from_token="p1", to_entity="polenta", verb="hates"),
            ProposedRelation(from_token="p0", to_token="p1", verb="reports"),
            ProposedRelation(from_entity="Cy", to_entity="polenta", verb="hates"),
        ),
    )
    result = bind_candidate(fact, dialogue, roster)
    assert result and result[1:] == (BOB, ALICE) and not result[0].relations
    for text in (
        "Ari reports that Cy hates polenta",
        "p1 reports that p0 hates polenta",
        "p0 reports that p2 hates polenta",
        "p0 likes p2",
    ):
        assert bind_candidate(fact.model_copy(update={"text": text}), dialogue, roster) is None
    multi = fact.model_copy(update={"source_message_indexes": (1, 2)})
    bound = bind_candidate(multi, dialogue, roster)
    assert bound and dialogue.citations(bound[0])[-1].author_id == ALICE
    fake = msg.model_copy(update={"mention_ids": (), "content": f"p1 <@{BOB}>"})
    assert "p1" not in Dialogue((fake,), {}).render(roster)[0][1]


async def test_durable_links_reject_prefix_and_conflicting_lower_rank(make_client):
    client, _ = make_client(llm=False)
    await client.start()
    await client.identity.register_alias(GUILD, BOB, "Marianne", AliasSource.DISCORD_USERNAME)
    await client.facts.remember(
        guild_id=GUILD,
        subject_id=ALICE,
        text="Ari works with Mari",
        entities=(ProposedEntity(name="Mari", kind=EntityKind.PERSON),),
        relations=(ProposedRelation(from_token=ALICE, to_entity="Mari", verb="works_with"),),
    )
    assert not await client.graph.between(GUILD, ALICE, BOB)
    await client.identity.register_alias(GUILD, BOB, "Mari", AliasSource.DISCORD_USERNAME)
    assert await client.graph.between(GUILD, ALICE, BOB)
    await client.identity.register_alias(GUILD, CY, "Mari", AliasSource.DISPLAY_NAME)
    assert not await client.graph.between(GUILD, ALICE, BOB)
    assert (await client.graph.relations_of(GUILD, ALICE))[0].dst_type == NodeType.ENTITY


async def test_incoming_contact_respects_audience_and_consent(make_client, event_factory):
    rows = [proposal("p0 taught p1 to fly a kite")]
    client, _ = make_client(llm=ScriptedLLM({"extraction": extraction_response(rows)}))
    await client.start()
    event = event_factory(content=f"I taught <@{BOB}> to fly a kite", mentions=(BOB,))
    await client.observe(event)
    await client.flush()
    with pytest.raises(MemoryAccessError):
        await client.graph.interaction_facts(GUILD, (BOB,))
    allowed = client.graph.for_audience(Audience(channel_id=event.channel_id, requester_id=CY))
    denied = client.graph.for_audience(Audience(channel_id="elsewhere", requester_id=CY))
    (record,) = await allowed.interaction_facts(GUILD, (BOB,))
    assert record.subject_id == ALICE
    assert not await denied.interaction_facts(GUILD, (BOB,))
    await client.admin.set_opt_out(GUILD, ALICE, True)
    assert not await allowed.interaction_facts(GUILD, (BOB,))


async def test_knowledge_paths_include_parallel_actions_once(make_client):
    client, _ = make_client(llm=False)
    await client.start()
    for verb in ("taught", "knows"):
        await client.facts.remember(
            guild_id=GUILD,
            subject_id=ALICE,
            text=f"Ari {verb} Bea at the workshop",
            relations=(ProposedRelation(from_token=ALICE, to_token=BOB, verb=verb),),
        )
    assert len(await client.graph.neighbors(GUILD, ALICE)) == 1
    paths = await client.graph.knowledge_paths(GUILD, ALICE, depth=3)
    assert sorted(path.relation_path for path in paths) == [("knows",), ("taught",)]
