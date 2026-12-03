"""FastAPI integration tests against real BLS Excel data + mocked Groq chat."""

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.cache import ChatResponseCache
from backend.chat_service import GroqChatService
from backend.config import Settings
from backend.data_loader import DataStore
from backend.main import create_app


def test_api_endpoints_with_real_bls_and_mocked_chat(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    repo_root = Path(__file__).resolve().parent.parent
    cache_path = Path(__file__).resolve().parent / "fixtures" / "test_api_cache.json"
    cache_path.unlink(missing_ok=True)
    try:
        settings = Settings(
            base_dir=repo_root,
            cache_file=cache_path,
        )
        store = DataStore()
        store.load_all(settings)
        cache = ChatResponseCache(cache_file=settings.cache_file)

        def groq_handler(_request):
            events = [
                "data: "
                + json.dumps(
                    {"choices": [{"delta": {"content": "Software Developers in Illinois earn strong salaries."}}]}
                )
                + "\n\n",
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(events).encode(),
            )

        chat_service = GroqChatService(
            settings=settings,
            store=store,
            cache=cache,
            client_factory=lambda _key: httpx.AsyncClient(transport=httpx.MockTransport(groq_handler)),
        )
        app = create_app(settings=settings, store=store, chat_service=chat_service, load_on_startup=False)
        with TestClient(app) as client:
            r = client.get("/api/health")
            assert r.status_code == 200
            health = r.json()
            assert health["bls"]["loaded"] is True
            assert health["bls"]["primary_area"] == "Illinois"
            assert health["api_key_configured"] is True
            assert health["chat_provider"] == "Groq"
            assert health["chat_model"] == settings.groq_model

            r = client.get("/api/bls/summary")
            assert r.status_code == 200
            summary = r.json()
            assert summary["loaded"] is True
            assert summary["kpis"]["detailed_occupation_count"] > 700
            assert 950 < summary["kpis"]["jobs_1000_sum"] < 1050

            r = client.get("/api/bls/data?search=Software&o_group=detailed&page=1&page_size=10")
            assert r.status_code == 200
            tbl = r.json()
            assert tbl["total"] >= 1
            assert any("Software" in row["OCC_TITLE"] for row in tbl["rows"])

            r = client.get("/api/bls/analytics?bin_size=15000")
            assert r.status_code == 200
            m2 = r.json()
            assert m2["loaded"] is True
            assert m2["observation_count"] > 600

            assert client.get("/api/crosswalk").status_code == 404
            uiuc_data = client.get("/api/uiuc/data")
            assert uiuc_data.status_code == 200
            assert all("crosswalk" not in name.lower() for name in uiuc_data.json()["files"])
            assert "illini_2024_25_major_role_share_comparison.csv" in uiuc_data.json()["files"]
            r = client.get("/api/uiuc/processed")
            assert r.status_code == 200
            processed = r.json()
            assert processed["loaded"] is True
            assert "illini_2024_25_market_similarity.csv" in processed["dataset_files"]
            assert len(processed["major_role_shares"]) > 0
            assert "UIUC estimate" in processed["market_similarity"][0]
            assert "UIUC estimate" in [row["Unnamed: 0"] for row in processed["market_similarity"]]
            assert "UIUC estimate" in processed["major_role_shares"][0]
            assert all("crosswalk" not in name.lower() for name in processed["dataset_files"])
            assert "illini_2024_25_major_role_similarity.csv" in processed["dataset_files"]
            assert "illini_2024_25_major_role_share_comparison.csv" in processed["dataset_files"]
            assert len(processed["major_role_similarity"]) == 3
            assert "UIUC major estimate" in processed["major_role_similarity"][0]
            assert len(processed["detailed_major_role_shares"]) == 20
            assert "UIUC major estimate" in processed["detailed_major_role_shares"][0]

            r = client.post("/api/chat/stream", json={"message": "What do software developers earn?", "history": []})
            assert r.status_code == 200
            assert "text/event-stream" in r.headers["content-type"]
            assert "Software Developers in Illinois" in r.text

            r = client.get("/")
            assert r.status_code == 200
            assert "Illinois &amp; UIUC Career Outcomes Explorer" in r.text
            page = r.text
            chart_ids = [
                'id="chart-uiuc-market-similarity"',
                'id="chart-uiuc-major-similarity"',
                'id="chart-uiuc-role-shares"',
                'id="chart-uiuc-major-role-shares"',
            ]
            assert all(chart_id in page for chart_id in chart_ids)
            assert [page.index(chart_id) for chart_id in chart_ids] == sorted(
                page.index(chart_id) for chart_id in chart_ids
            )
            assert page.index('id="uiuc-data-card"') > page.index(chart_ids[-1])
    finally:
        cache_path.unlink(missing_ok=True)


def test_uiuc_pdf_chunks_propagate_to_api():
    store = DataStore(
        uiuc_files=["illini_success_report_24-25.pdf"],
        uiuc_pdf_chunks=[
            {
                "file": "illini_success_report_24-25.pdf",
                "page": 4,
                "text": "Graduate Outcomes Median Salary $79,000",
            }
        ],
    )
    app = create_app(store=store, load_on_startup=False)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        report = client.get("/api/uiuc/data").json()

    assert health["uiuc"]["pdf_page_count"] == 1
    assert report["loaded"] is True
    assert report["pdf_chunks"][0]["page"] == 4
    assert "$79,000" in report["pdf_chunks"][0]["text"]
