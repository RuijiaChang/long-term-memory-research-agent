import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient

from paper_ingestion.api import app


def test_health_returns_ok_with_unconfigured_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert {"postgres", "redis", "chroma"} <= set(body["services"])


def test_health_reports_service_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    from paper_ingestion import api

    monkeypatch.setattr(
        api,
        "health_report",
        lambda: {
            "status": "ok",
            "services": {
                "postgres": {"status": "ok"},
                "redis": {"status": "ok"},
                "chroma": {"status": "ok"},
            },
        },
    )

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json()["services"]["postgres"]["status"] == "ok"
