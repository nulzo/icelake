"""Shared fixtures and deterministic fakes for the test suite."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from icelake.adapters.in_memory.store import InMemoryStore
from icelake.adapters.in_memory.vectors import InMemoryVectorIndex
from icelake.adapters.mongo import MongoStore
from icelake.adapters.sqlite.connection import SqliteConnection
from icelake.adapters.sqlite.store import SqliteStore
from icelake.adapters.sqlite.vectors import SqliteVectorIndex
from icelake.api.client import DiscordMemory
from icelake.config import MemoryConfig
from icelake.models.events import MessageEvent
from icelake.ports.clock import FixedClock, IdGen, SystemClock, UlidIdGen
from icelake.ports.llm import ChatRequest, ChatResponse
from icelake.ports.vectors import VectorIndex

MongoStoreFactory = Callable[[], AbstractAsyncContextManager[MongoStore]]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live-mongo", action="store_true", help="Enable disposable MongoDB tests")


def _check_mongo_database(store: MongoStore, database: str) -> None:
    if store.db.name != database:
        raise ValueError("Mongo test store must target its exact generated database")


@asynccontextmanager
async def mongo_test_store(config: pytest.Config) -> AsyncIterator[MongoStore]:
    if not config.getoption("--live-mongo"):
        pytest.skip("MongoDB tests require --live-mongo")
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        pytest.fail("--live-mongo requires MONGODB_URI")
    database = f"icelake_test_{uuid4().hex}"
    store = MongoStore(uri, database=database)
    try:
        _check_mongo_database(store, database)
        try:
            await store.setup()
            _check_mongo_database(store, database)
            if not await store.ping():
                pytest.fail("MongoDB test database ping failed")
            yield store
        finally:
            _check_mongo_database(store, database)
            await store.db.client.drop_database(database)
    finally:
        await store.close()


@pytest.fixture()
def mongo_store_factory(pytestconfig: pytest.Config) -> MongoStoreFactory:
    return lambda: mongo_test_store(pytestconfig)


@pytest.fixture()
async def mongo_store(mongo_store_factory: MongoStoreFactory) -> AsyncIterator[MongoStore]:
    async with mongo_store_factory() as backend:
        yield backend


@pytest.fixture(params=["in_memory", "sqlite", "mongo"])
async def store(
    request: pytest.FixtureRequest, mongo_store_factory: MongoStoreFactory
) -> AsyncIterator[InMemoryStore | SqliteStore | MongoStore]:
    if request.param == "mongo":
        async with mongo_store_factory() as backend:
            yield backend
        return
    local = InMemoryStore() if request.param == "in_memory" else SqliteStore("sqlite://:memory:")
    try:
        await local.setup()
        yield local
    finally:
        await local.close()


@pytest.fixture(params=["in_memory", "sqlite"])
async def vectors(request: pytest.FixtureRequest) -> AsyncIterator[VectorIndex]:
    if request.param == "in_memory":
        index = InMemoryVectorIndex()
        await index.setup()
        yield index
        return
    connection = SqliteConnection("sqlite://:memory:")
    try:
        await connection.connect()
        sqlite_index = SqliteVectorIndex(connection)
        await sqlite_index.setup()
        yield sqlite_index
    finally:
        await connection.close()


class ScriptedLLM:
    """Deterministic ChatLLM fake: maps purpose → canned JSON responses."""

    def __init__(
        self,
        responses: dict[str, str | Callable[[ChatRequest], str]] | None = None,
    ) -> None:
        self.responses = responses or {}
        self.calls: list[ChatRequest] = []

    @property
    def model_name(self) -> str:
        return "scripted-test-model"

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        handler = self.responses.get(request.purpose)
        if handler is None and request.purpose == "citation":
            ids = [json.loads(line)["id"] for line in request.messages[-1].content.splitlines()]
            handler = json.dumps({"supported_ids": ids})
        if handler is None:
            return ChatResponse(
                text="{}", prompt_tokens=10, completion_tokens=5, model=self.model_name
            )
        text = handler(request) if callable(handler) else handler
        return ChatResponse(
            text=text,
            prompt_tokens=len(request.messages[0].content) // 4,
            completion_tokens=len(text) // 4,
            model=self.model_name,
        )


def extraction_response(operations: list[dict]) -> str:
    return json.dumps({"operations": operations})


class ExplodingLLM(ScriptedLLM):
    """LLM that always raises — dead-letter path testing."""

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        raise RuntimeError("llm provider exploded")


class SeqIdGen(IdGen):
    """Sequential ids for readable assertions."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._delegate = UlidIdGen()

    def new_id(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}_test_{self._counters[prefix]:04d}"


@pytest.fixture()
def fixed_clock():
    return FixedClock(datetime(2026, 8, 24, 12, 0, 0, tzinfo=UTC))


def make_config(**overrides) -> MemoryConfig:
    values: dict = {
        "recovery": {"max_attempts": 1},  # Legacy immediate-dead-letter scenarios.
        "access": {"require_audience": False},  # Trusted control-plane fixtures.
        "storage": "sqlite://:memory:",
        "batching": {
            "batch_size_messages": 3,
            "max_age_seconds": 60,
            "lease_seconds": 120,
        },
        "workers": {"enabled": False},
        "embeddings": "hashing",
        "extraction": {"noise_gate": True},
    }
    values.update(overrides)
    return MemoryConfig(**values)


@pytest.fixture()
async def make_client(fixed_clock):
    clients: list[DiscordMemory] = []
    """Factory producing fully-wired clients with scripted LLMs.

    ``llm=False`` builds a client with NO llm (degraded-mode paths).
    """

    def _make(
        llm=None, config: MemoryConfig | None = None, id_gen: IdGen | None = None
    ) -> tuple[DiscordMemory, ScriptedLLM | None]:
        if llm is False:
            client = DiscordMemory(
                config or make_config(),
                clock=fixed_clock,
                id_gen=id_gen or SeqIdGen(),
                llm=None,
            )
            clients.append(client)
            return client, None
        resolved_llm = (
            llm
            if llm is not None
            else ScriptedLLM(
                {
                    "extraction": extraction_response([]),
                }
            )
        )
        client = DiscordMemory(
            config or make_config(),
            clock=fixed_clock,
            id_gen=id_gen or SeqIdGen(),
            llm=resolved_llm,
        )
        clients.append(client)
        return client, resolved_llm

    yield _make
    for client in clients:
        await client.close(drain=False)


@pytest.fixture()
def event_factory(fixed_clock):
    counter = {"n": 0}

    def _make(
        *,
        author_id: str = "100000000000000001",
        content: str = "",
        guild_id: str = "500000000000000001",
        mentions: tuple[str, ...] = (),
        display_name: str = "alice",
        username: str = "alice_u",
    ) -> MessageEvent:
        counter["n"] += 1
        return MessageEvent(
            message_id=f"900000000000000{counter['n']:03d}",
            guild_id=guild_id,
            channel_id="700000000000000001",
            author_id=author_id,
            content=content,
            created_at=fixed_clock.now(),
            author_display_name=display_name,
            author_username=username,
            mention_ids=mentions,
        )

    return _make


SYSTEM_CLOCK = SystemClock()
