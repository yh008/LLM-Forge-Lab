from __future__ import annotations

from fastapi.testclient import TestClient

from llm_demos.main import app


client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_python_endpoint() -> None:
    response = client.post("/api/python/analyze", json={"text": "FastAPI Milvus"})
    assert response.status_code == 200
    assert response.json()["words"] == 2


def test_todo_endpoint() -> None:
    response = client.post("/api/todos", json={"title": "learn FastAPI", "done": False})
    assert response.status_code == 200
    assert response.json()["title"] == "learn FastAPI"


def test_security_endpoint() -> None:
    response = client.post("/api/security/check", json={"text": "password=secret"})
    assert response.status_code == 200
    assert response.json()["safe"] is False

