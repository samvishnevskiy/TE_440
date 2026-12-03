"""Tests for response cache and Groq streaming & error handling (mocked, 0 API tokens)."""

import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd

from backend.cache import ChatResponseCache, normalize_query
from backend.chat_service import GroqChatService, build_data_context
from backend.config import Settings
from backend.data_loader import DataStore

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _client_factory(handler):
    return lambda _key: httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _stream_response(*texts: str) -> httpx.Response:
    events = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": text}}]})
        + "\n\n"
        for text in texts
    ]
    events.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(events).encode(),
    )


def test_chat_streaming_and_cache_hit(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    cache_path = FIXTURES_DIR / "test_chat_cache.json"
    cache_path.unlink(missing_ok=True)
    request_payloads = []

    def handler(request):
        assert request.url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-fake-key"
        payload = json.loads(request.content)
        request_payloads.append(payload)
        return _stream_response("Illinois ", "software roles ", "pay well.")

    try:
        settings = Settings(base_dir=FIXTURES_DIR, cache_file=cache_path)
        cache = ChatResponseCache(cache_file=settings.cache_file)
        service = GroqChatService(
            settings=settings,
            store=DataStore(primary_area="Illinois", bls_files=["state.xlsx"]),
            cache=cache,
            client_factory=_client_factory(handler),
        )

        async def _run():
            status, stream = await service.prepare_and_stream(
                "What do software roles pay?",
                history=[{"role": "user", "content": "Previous question"}],
            )
            assert status == 200
            events = [chunk async for chunk in stream]
            joined = "".join(events)
            assert '"cached": false' in joined
            assert "Illinois " in joined
            assert request_payloads[0]["model"] == settings.groq_model
            assert request_payloads[0]["reasoning_format"] == "hidden"
            assert request_payloads[0]["messages"][0]["role"] == "system"
            assert request_payloads[0]["messages"][1] == {
                "role": "user",
                "content": "Previous question",
            }
            assert request_payloads[0]["messages"][-1]["role"] == "user"

            status2, stream2 = await service.prepare_and_stream(
                "  what do software roles pay  ",
                history=[{"role": "user", "content": "Different history is excluded from cache key"}],
            )
            assert status2 == 200
            joined2 = "".join([chunk async for chunk in stream2])
            assert '"cached": true' in joined2
            assert "software roles" in joined2
            assert len(request_payloads) == 1

        asyncio.run(_run())
    finally:
        cache_path.unlink(missing_ok=True)


def test_missing_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings(base_dir=FIXTURES_DIR, cache_file=FIXTURES_DIR / "unused_cache.json")
    service = GroqChatService(
        settings=settings,
        store=DataStore(),
        cache=ChatResponseCache(cache_file=settings.cache_file),
    )
    status, payload = asyncio.run(service.prepare_and_stream("Hello?"))
    assert status == 503
    assert payload["code"] == "MISSING_GROQ_API_KEY"


def test_rate_limit_429_handling(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    settings = Settings(base_dir=FIXTURES_DIR, cache_file=FIXTURES_DIR / "unused_cache.json")
    service = GroqChatService(
        settings=settings,
        store=DataStore(),
        cache=ChatResponseCache(cache_file=settings.cache_file),
        client_factory=_client_factory(
            lambda _request: httpx.Response(
                429,
                json={"error": {"message": "rate limit exceeded"}},
            )
        ),
    )
    status, payload = asyncio.run(service.prepare_and_stream("Test rate limit", use_cache=False))
    assert status == 429
    assert payload["code"] == "RATE_LIMIT"
    assert "rate limit exceeded" in payload["message"]


def test_initial_api_error_preserves_upstream_503_status(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    settings = Settings(base_dir=FIXTURES_DIR, cache_file=FIXTURES_DIR / "unused_cache.json")
    service = GroqChatService(
        settings=settings,
        store=DataStore(),
        cache=ChatResponseCache(cache_file=settings.cache_file),
        client_factory=_client_factory(
            lambda _request: httpx.Response(
                503,
                json={"error": {"message": "service unavailable"}},
            )
        ),
    )
    status, payload = asyncio.run(service.prepare_and_stream("Test service unavailable", use_cache=False))
    assert status == 503
    assert payload["code"] == "API_ERROR"
    assert "service unavailable" in payload["message"]


def test_empty_provider_stream_is_reported_as_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    settings = Settings(base_dir=FIXTURES_DIR, cache_file=FIXTURES_DIR / "unused_cache.json")
    service = GroqChatService(
        settings=settings,
        store=DataStore(),
        cache=ChatResponseCache(cache_file=settings.cache_file),
        client_factory=_client_factory(lambda _request: _stream_response()),
    )

    async def _run():
        status, stream = await service.prepare_and_stream("Test empty response", use_cache=False)
        assert status == 200
        events = [event async for event in stream]
        assert any('"code": "EMPTY_RESPONSE"' in event for event in events)

    asyncio.run(_run())


def test_normalize_query():
    assert normalize_query("  Top Jobs in Chicago?! ") == "top jobs in chicago"


def test_data_context_lists_processed_uiuc_datasets():
    role_shares = pd.DataFrame(
        {
            "soc_major_role": [f"Role {index}" for index in range(22)],
            "soc_code": [f"{index:02d}-0000" for index in range(22)],
            "illinois": [0.1] * 22,
            "u_s_median": [0.2] * 22,
            "uiuc_proxy": [0.3] * 22,
            "combined_share": [0.3] * 22,
        }
    )
    similarity = pd.DataFrame(
        {
            "unnamed_0": ["Illinois", "U.S. median", "UIUC proxy"],
            "illinois": [1.0, 0.9, 0.6],
            "u_s_median": [0.9, 1.0, 0.5],
            "uiuc_proxy": [0.6, 0.5, 1.0],
        }
    )
    detailed_roles = pd.DataFrame(
        {
            "soc_code": ["11-1011", "15-1252"],
            "detailed_occupation": ["Chief Executives", "Software Developers"],
            "illinois": [0.02, 0.04],
            "u_s_median": [0.03, 0.05],
            "uiuc_major_proxy": [0.01, 0.06],
        }
    )
    major_similarity = pd.DataFrame(
        {
            "unnamed_0": ["Illinois", "U.S. median", "UIUC major proxy"],
            "illinois": [1.0, 0.9, 0.15],
            "u_s_median": [0.9, 1.0, 0.13],
            "uiuc_major_proxy": [0.15, 0.13, 1.0],
        }
    )
    store = DataStore(
        uiuc_files=[
            "illini_2024_25_role_share_comparison.csv",
            "illini_2024_25_market_similarity.csv",
            "illini_2024_25_major_role_share_comparison.csv",
            "illini_2024_25_major_role_similarity.csv",
        ],
        uiuc_tables=[
            {
                "file": "illini_2024_25_role_share_comparison.csv",
                "sheet": "csv",
                "columns": list(role_shares.columns),
                "row_count": len(role_shares),
                "df": role_shares,
            },
            {
                "file": "illini_2024_25_market_similarity.csv",
                "sheet": "csv",
                "columns": list(similarity.columns),
                "row_count": len(similarity),
                "df": similarity,
            },
            {
                "file": "illini_2024_25_major_role_share_comparison.csv",
                "sheet": "csv",
                "columns": list(detailed_roles.columns),
                "row_count": len(detailed_roles),
                "df": detailed_roles,
            },
            {
                "file": "illini_2024_25_major_role_similarity.csv",
                "sheet": "csv",
                "columns": list(major_similarity.columns),
                "row_count": len(major_similarity),
                "df": major_similarity,
            },
        ],
    )

    vector_context = build_data_context(store, "Show me the full career breakdown vector")
    assert "COMPLETE UIUC CAREER ROLE-SHARE VECTOR" in vector_context
    assert vector_context.count("UIUC proxy=30.0%") == 22
    assert "not observed graduate job placement" in vector_context

    similarity_context = build_data_context(store, "How similar are these job-market distributions?")
    assert "COMPLETE UIUC MARKET-SIMILARITY MATRIX" in similarity_context
    assert similarity_context.count("UIUC proxy=") == 3

    major_vector_context = build_data_context(store, "Show the full detailed major proxy role vector")
    assert "COMPLETE UIUC MAJOR-PROXY DETAILED ROLE-SHARE VECTOR" in major_vector_context
    assert major_vector_context.count("UIUC major estimate=") == 2
    assert "not observed job placements" in major_vector_context

    major_similarity_context = build_data_context(store, "How similar is the detailed major role mix?")
    assert "COMPLETE UIUC MAJOR-PROXY ROLE-SIMILARITY MATRIX" in major_similarity_context
    assert major_similarity_context.count("UIUC major proxy=") == 3

    ordinary_context = build_data_context(store, "Explain salary levels for software engineers")
    assert "COMPLETE UIUC CAREER ROLE-SHARE VECTOR" not in ordinary_context


def test_chat_request_includes_full_role_vector_when_requested(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    role_shares = pd.DataFrame(
        {
            "soc_major_role": [f"Role {index}" for index in range(22)],
            "soc_code": [f"{index:02d}-0000" for index in range(22)],
            "illinois": [0.1] * 22,
            "u_s_median": [0.2] * 22,
            "uiuc_proxy": [0.3] * 22,
            "combined_share": [0.3] * 22,
        }
    )
    detailed_roles = pd.DataFrame(
        {
            "soc_code": ["11-1011", "15-1252"],
            "detailed_occupation": ["Chief Executives", "Software Developers"],
            "illinois": [0.02, 0.04],
            "u_s_median": [0.03, 0.05],
            "uiuc_major_proxy": [0.01, 0.06],
        }
    )
    store = DataStore(
        uiuc_files=[
            "illini_2024_25_role_share_comparison.csv",
            "illini_2024_25_major_role_share_comparison.csv",
        ],
        uiuc_tables=[
            {
                "file": "illini_2024_25_role_share_comparison.csv",
                "sheet": "csv",
                "columns": list(role_shares.columns),
                "row_count": len(role_shares),
                "df": role_shares,
            },
            {
                "file": "illini_2024_25_major_role_share_comparison.csv",
                "sheet": "csv",
                "columns": list(detailed_roles.columns),
                "row_count": len(detailed_roles),
                "df": detailed_roles,
            },
        ],
    )
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return _stream_response("Here is the full role-share vector.")

    cache_path = FIXTURES_DIR / "test_role_vector_cache.json"
    cache_path.unlink(missing_ok=True)
    settings = Settings(base_dir=FIXTURES_DIR, cache_file=cache_path)
    service = GroqChatService(
        settings=settings,
        store=store,
        cache=ChatResponseCache(cache_file=settings.cache_file),
        client_factory=_client_factory(handler),
    )

    async def _run():
        status, stream = await service.prepare_and_stream(
            "Show the full major proxy career breakdown vector",
            use_cache=False,
        )
        assert status == 200
        [event async for event in stream]

    try:
        asyncio.run(_run())
        prompt = payloads[0]["messages"][-1]["content"]
        assert prompt.count("UIUC proxy=30.0%") == 22
        assert prompt.count("UIUC major estimate=") == 2
    finally:
        cache_path.unlink(missing_ok=True)
