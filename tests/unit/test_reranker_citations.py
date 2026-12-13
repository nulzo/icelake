"""Reranker port + closed-ID citation contract tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from icelake.adapters.rerankers import OpenAICompatReranker, build_reranker
from icelake.config import RerankerConfig, RerankerProvider, RetrievalConfig
from icelake.errors import ConfigError
from icelake.models.facts import FactCategory, FactRecord, SourceRef, SourceRole
from icelake.models.retrieval import Citation, RecallQuery, ScoredFact
from icelake.retrieval.injection import InjectionBuilder, fact_citations
from icelake.retrieval.service import RecallService

GUILD = "500000000000000001"
ALICE = "100000000000000001"
NOW = datetime(2026, 8, 24, 12, 0, 0, tzinfo=UTC)


def _fact(text: str, fact_id: str = "fct_1") -> FactRecord:
    return FactRecord(
        id=fact_id,
        guild_id=GUILD,
        subject_id=ALICE,
        text=text,
        category=FactCategory.INTERESTS,
        created_at=NOW,
        updated_at=NOW,
        observed_at=NOW,
        valid_from=NOW,
        citations=(
            SourceRef(
                message_id="m1",
                channel_id="c1",
                guild_id=GUILD,
                author_id=ALICE,
                author_name="alice",
                content_snippet=text[:80],
                message_url="",
                role=SourceRole.PRIMARY,
            ),
        ),
    )


class _StubReranker:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    async def score(self, query: str, documents):
        self.calls.append((query, list(documents)))
        return tuple(self._scores)


class _ExplodingReranker:
    async def score(self, query: str, documents):
        raise RuntimeError("reranker exploded")


class _MismatchReranker:
    async def score(self, query: str, documents):
        return ()


class TestRerankerAdapters:
    def test_none_provider_returns_none(self) -> None:
        assert build_reranker(RerankerConfig(provider=RerankerProvider.NONE)) is None

    def test_openai_requires_base_url_and_model(self) -> None:
        with pytest.raises(ConfigError):
            RerankerConfig(provider=RerankerProvider.OPENAI, model="x")

    def test_local_requires_sentence_transformers(self, monkeypatch) -> None:
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
        with pytest.raises(ConfigError, match="local-embeddings"):
            build_reranker(RerankerConfig(provider=RerankerProvider.LOCAL))

    def test_from_spec_none(self) -> None:
        assert RerankerConfig.from_spec("none").provider is RerankerProvider.NONE

    def test_from_spec_local(self) -> None:
        config = RerankerConfig.from_spec("local")
        assert config.provider is RerankerProvider.LOCAL
        assert config.model == "sentence-transformers/bge-reranker-v2-m3"

    def test_from_spec_openrouter(self) -> None:
        config = RerankerConfig.from_spec(
            "openai://key@openrouter.ai/api/v1?model=voyageai/rerank-2.5-lite"
        )
        assert config.provider is RerankerProvider.OPENAI
        assert config.base_url == "https://openrouter.ai/api/v1"
        assert config.api_key == "key"
        assert config.model == "voyageai/rerank-2.5-lite"

    def test_from_spec_openrouter_default_model(self) -> None:
        config = RerankerConfig.from_spec("openai://key@openrouter.ai/api/v1")
        assert config.model == "voyageai/rerank-2.5-lite"

    def test_from_spec_unknown_raises(self) -> None:
        with pytest.raises(ConfigError, match="unknown reranker spec"):
            RerankerConfig.from_spec("bogus")

    def test_retrieval_config_coerces_reranker_url(self) -> None:
        config = RetrievalConfig(reranker="openai://key@openrouter.ai/api/v1")
        assert config.reranker.provider is RerankerProvider.OPENAI
        assert config.reranker.model == "voyageai/rerank-2.5-lite"


class TestOpenRouterReranker:
    def _client(self, transport: httpx.MockTransport) -> OpenAICompatReranker:
        reranker = OpenAICompatReranker(
            RerankerConfig(
                provider=RerankerProvider.OPENAI,
                base_url="https://openrouter.ai/api/v1",
                api_key="key",
                model="voyageai/rerank-2.5-lite",
            )
        )
        reranker._client = httpx.AsyncClient(transport=transport)
        return reranker

    async def test_scores_aligned_to_input_order(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.1},
                        {"index": 0, "relevance_score": 0.9},
                    ]
                },
            )

        reranker = self._client(httpx.MockTransport(handler))
        scores = await reranker.score("table tennis", ["plays table tennis", "likes chess"])
        assert scores == (0.9, 0.1)
        assert captured["url"] == "https://openrouter.ai/api/v1/rerank"
        assert captured["auth"] == "Bearer key"
        assert captured["body"]["model"] == "voyageai/rerank-2.5-lite"
        assert captured["body"]["query"] == "table tennis"
        assert captured["body"]["documents"] == ["plays table tennis", "likes chess"]
        assert captured["body"]["top_n"] == 2
        await reranker.aclose()

    async def test_empty_documents_short_circuit(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise AssertionError("should not call the network")

        reranker = self._client(httpx.MockTransport(handler))
        assert await reranker.score("q", []) == ()

    async def test_http_error_raises_for_recall_to_degrade(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        reranker = self._client(httpx.MockTransport(handler))
        with pytest.raises(httpx.HTTPStatusError):
            await reranker.score("q", ["doc"])

    async def test_missing_results_returns_zeros(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={})

        reranker = self._client(httpx.MockTransport(handler))
        assert await reranker.score("q", ["a", "b"]) == (0.0, 0.0)


class TestRerankerDegrade:
    async def test_recall_degrades_when_reranker_fails(self, make_client) -> None:
        client, _ = make_client(llm=False)
        client._reranker = _ExplodingReranker()
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        result = await client.recall(
            RecallQuery(guild_id=GUILD, text="table tennis", subject_ids=(ALICE,))
        )
        assert result.facts
        assert result.facts[0].rerank_score is None
        await client.close()

    async def test_recall_degrades_on_score_arity_mismatch(self, make_client) -> None:
        client, _ = make_client(llm=False)
        client._reranker = _MismatchReranker()
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        result = await client.recall(
            RecallQuery(guild_id=GUILD, text="table tennis", subject_ids=(ALICE,))
        )
        assert result.facts
        assert result.facts[0].rerank_score is None
        await client.close()

    async def test_rerank_aligns_scores_to_stored_docs_not_stale_pool(self) -> None:
        ghost = ("fct_ghost", 0.9, (0.5, 0.0, 0.0, 0.0), ())
        real = ("fct_real", 0.4, (0.4, 0.0, 0.0, 0.0), ())
        reranker = _StubReranker([0.7])
        service = RecallService(
            store=None,  # type: ignore[arg-type]
            vectors=None,
            embedder=None,
            reranker=reranker,
            config=RetrievalConfig(),
        )
        scored, scores, failed = await service._apply_reranker(
            RecallQuery(guild_id=GUILD, text="table tennis"),
            [ghost, real],
            (_fact("plays table tennis", fact_id="fct_real"),),
        )
        assert reranker.calls[0][1] == ["plays table tennis"]
        assert scores == {"fct_real": 0.7}
        assert not failed
        assert [item[0] for item in scored] == ["fct_real"]

    async def test_recall_uses_reranker_scores(self, make_client) -> None:
        client, _ = make_client(llm=False)
        reranker = _StubReranker([0.9, 0.1])
        client._reranker = reranker
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        await client.facts.remember(
            guild_id=GUILD, subject_id=ALICE, text="likes playing chess on weekends"
        )
        result = await client.recall(
            RecallQuery(guild_id=GUILD, text="table tennis", subject_ids=(ALICE,))
        )
        assert result.facts
        assert result.facts[0].rerank_score == 0.9
        assert reranker.calls
        await client.close()

    async def test_recall_no_reranker_keeps_hybrid_order(self, make_client) -> None:
        client, _ = make_client(llm=False)
        client._reranker = None
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        result = await client.recall(
            RecallQuery(guild_id=GUILD, text="table tennis", subject_ids=(ALICE,))
        )
        assert result.facts
        assert result.facts[0].rerank_score is None
        await client.close()

    async def test_threshold_drops_low_rerank_scores(self, make_client) -> None:
        from tests.conftest import make_config

        config = make_config(retrieval={"reranker_threshold": 0.5, "reranker_pool_size": 8})
        client, _ = make_client(llm=False, config=config)
        client._reranker = _StubReranker([0.9, 0.1])
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        await client.facts.remember(
            guild_id=GUILD, subject_id=ALICE, text="likes playing chess on weekends"
        )
        result = await client.recall(
            RecallQuery(guild_id=GUILD, text="table tennis", subject_ids=(ALICE,))
        )
        assert result.facts
        assert all(
            f.rerank_score is None or f.rerank_score >= 0.5 for f in result.facts if f.rerank_score
        )
        await client.close()

    async def test_empty_query_skips_reranker(self, make_client) -> None:
        client, _ = make_client(llm=False)
        reranker = _StubReranker([0.9])
        client._reranker = reranker
        await client.start()
        await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays table tennis")
        result = await client.recall(RecallQuery(guild_id=GUILD, subject_ids=(ALICE,)))
        assert result.facts
        assert reranker.calls == []
        assert result.facts[0].rerank_score is None
        await client.close()


@pytest.mark.parametrize("scope", ["guild", "server"])
async def test_ineligible_candidates_never_cross_reranker_boundary(scope: str) -> None:
    from collections import Counter
    from collections.abc import Sequence

    from icelake.adapters.in_memory.store import InMemoryStore
    from icelake.identity.guards import BotGuard
    from icelake.models.retrieval import ChannelName, Scope

    records = (
        _fact("allowed", "allowed").model_copy(update={"subject_id": None}),
        _fact("blocked", "blocked").model_copy(update={"subject_id": "blocked"}),
        _fact("bot", "bot").model_copy(update={"subject_id": "bot"}),
        _fact("excluded", "excluded").model_copy(update={"subject_id": "excluded"}),
        _fact("inactive", "inactive").model_copy(update={"superseded_by_id": "new"}),
        _fact("personal", "personal"),
        _fact("shared private", "shared").model_copy(update={"related_user_ids": ("blocked",)}),
    )

    class CandidateStore(InMemoryStore):
        async def top_strength_facts(self, *args, **kwargs):
            return records

    class RecordingReranker:
        def __init__(self) -> None:
            self.documents: list[str] = []

        async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
            self.documents.extend(documents)
            return tuple(0.9 for _ in documents)

    store = CandidateStore()
    for record in records:
        await store.insert_fact(record)
    checks: Counter[str] = Counter()

    async def blocked(guild_id: str, user_id: str) -> bool:
        checks[user_id] += 1
        return user_id == "blocked"

    guard = BotGuard()
    guard.register("bot")
    reranker = RecordingReranker()
    service = RecallService(
        store=store,
        vectors=None,
        embedder=None,
        reranker=reranker,
        config=RetrievalConfig(),
        guard=guard,
        is_subject_blocked=blocked,
    )
    result = await service.recall(
        RecallQuery(
            guild_id=GUILD,
            text="private",
            scope=Scope(scope),
            exclude_ids=("excluded",),
            channels=frozenset({ChannelName.BASELINE}),
        )
    )
    expected = {"allowed", "personal"} if scope == "guild" else {"allowed"}
    assert set(reranker.documents) == expected
    assert {sf.fact.text for sf in result.facts} == expected
    assert all(count <= 2 for count in checks.values())


@pytest.mark.parametrize("failure", [False, True])
async def test_withdrawal_mid_rerank_never_returns_a_stale_source(make_client, failure):
    client, _ = make_client(llm=False)
    await client.start()
    await client.facts.remember(
        guild_id=GUILD,
        subject_id=ALICE,
        text="Alice plays tennis on Tuesdays",
        source_refs=(SourceRef(guild_id=GUILD, channel_id="2", author_id=ALICE, message_id="100"),),
    )
    await client.facts.remember(
        guild_id=GUILD,
        subject_id=ALICE,
        text="Alice plays tennis on Saturdays",
    )
    calls = []

    class DeleteDuringRanking:
        async def score(self, query, documents):
            calls.append(documents)
            await client.delete_source(GUILD, "100")
            if failure:
                raise TimeoutError
            return tuple(0.9 for _ in documents)

    client._reranker = DeleteDuringRanking()
    result = await client.recall(RecallQuery(guild_id=GUILD, subject_ids=(ALICE,), text="tennis"))
    assert len(calls) == 1 and len(calls[0]) == 2
    assert [item.fact.text for item in result.facts] == ["Alice plays tennis on Saturdays"]
    await client.close()


async def test_consent_changed_during_rerank_is_checked_again(make_client) -> None:
    client, _ = make_client(llm=False)
    await client.start()
    await client.facts.remember(guild_id=GUILD, subject_id=ALICE, text="plays tennis")

    class OptOutReranker:
        async def score(self, query, documents):
            await client._store.set_opt_out(GUILD, ALICE, True)
            return tuple(0.9 for _ in documents)

    client._reranker = OptOutReranker()
    result = await client.recall(
        RecallQuery(
            guild_id=GUILD,
            subject_ids=(ALICE,),
            text="tennis",
        )
    )
    assert not result.facts
    await client.close(drain=False)


class TestCitationEnrichment:
    def test_citation_model_accepts_enriched_fields(self) -> None:
        citation = Citation(
            ref="mem:1",
            fact_id="fct_a",
            url="https://discord.com/channels/g/c/m1",
            message_id="m1",
            channel_id="c1",
            score=0.87,
            rerank_score=0.92,
        )
        assert citation.message_id == "m1"
        assert citation.channel_id == "c1"
        assert citation.score == 0.87
        assert citation.rerank_score == 0.92

    def test_primary_citation_enriched_from_scored_fact(self) -> None:
        record = _fact("plays table tennis")
        scored = ScoredFact(fact=record, score=0.9, rerank_score=0.85)
        citation = fact_citations(scored, GUILD, 1)[0]
        assert citation is not None
        assert citation.message_id == "m1"
        assert citation.channel_id == "c1"
        assert citation.score == 0.9
        assert citation.rerank_score == 0.85
        assert citation.subject_name == ALICE
        assert citation.url.endswith("/c1/m1")

    def test_primary_citation_prefers_display_name(self) -> None:
        record = _fact("plays table tennis")
        scored = ScoredFact(fact=record, score=0.9)
        citation = fact_citations(scored, GUILD, 1, display_name="bob")[0]
        assert citation is not None
        assert citation.subject_name == "bob"

    def test_primary_citation_none_when_no_source(self) -> None:
        record = _fact("plays table tennis").model_copy(update={"citations": ()})
        scored = ScoredFact(fact=record, score=0.9)
        assert fact_citations(scored, GUILD, 1) == ()

    def test_injection_emits_rich_citation_objects(self) -> None:
        builder = InjectionBuilder()
        scored = ScoredFact(fact=_fact("plays table tennis"), score=0.77, rerank_score=0.88)
        _block, citations, _trimmed = builder.build(
            asker_id=ALICE,
            facts_by_section={"asker": (scored,)},
            summaries={},
            token_budget=5_000,
            guild_id=GUILD,
            display_names={"asker": "alice"},
        )
        assert len(citations) == 1
        assert citations[0].ref == "mem:1"
        assert citations[0].message_id == "m1"
        assert citations[0].channel_id == "c1"
        assert citations[0].score == 0.77
        assert citations[0].rerank_score == 0.88
        assert citations[0].subject_name == "alice"
        assert "[mem:1]" not in _block  # plain facts; tags never reach the model
