from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.settings import Settings

ALPHA = {"X-Workspace": "alpha", "Authorization": "Bearer alpha-test-token-with-sufficient-length"}
BETA = {"X-Workspace": "beta", "Authorization": "Bearer beta-test-token-with-sufficient-length"}
SAMPLE = b"Report every suspected security incident to the on-call engineer within 30 minutes."


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        evaluation_dir=tmp_path / "evaluation",
        allowed_hosts=("testserver",),
        workspace_tokens={
            "alpha": ALPHA["Authorization"].split()[1],
            "beta": BETA["Authorization"].split()[1],
        },
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as session:
        yield session


def ingest(client, headers=ALPHA):
    response = client.post(
        "/api/documents",
        files={"file": ("handbook.md", SAMPLE)},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()["document"]


def test_ingestion_search_qa_and_source_link(client):
    assert client.get("/api/health").json()["auth_required"]
    document = ingest(client)
    assert ingest(client)["id"] == document["id"]
    hits = client.post(
        "/api/search",
        json={"query": "how soon report a suspected security incident"},
        headers=ALPHA,
    ).json()["hits"]
    assert hits[0]["document_id"] == document["id"]
    result = client.post(
        "/api/qa",
        json={"question": "How soon should I report a suspected security incident?"},
        headers=ALPHA,
    ).json()
    assert result["status"] == "completed"
    citation = result["citations"][0]
    assert citation["quote"] in SAMPLE.decode()
    chunks = client.get(f"/api/documents/{document['id']}/chunks", headers=ALPHA).json()["chunks"]
    assert citation["id"] == chunks[0]["id"]
    assert client.get("/api/overview", headers=ALPHA).json()["documents"] == 1
    assert client.get("/api/monitoring", headers=ALPHA).json()["request_count"] >= 7


def test_workspace_isolation_and_auth(client):
    document = ingest(client)
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={**ALPHA, "X-Workspace": "beta"}).status_code == 401
    assert client.get("/api/documents", headers=BETA).json() == {"documents": []}
    assert client.get(f"/api/documents/{document['id']}/chunks", headers=BETA).status_code == 404
    assert client.post("/api/search", json={"query": "security"}, headers=BETA).json()["hits"] == []


def test_single_use_approval_concurrent_claim_and_cross_workspace(client):
    question = {"question": "What was total revenue by region in 2025?", "route": "sql"}
    run = client.post("/api/agents/run", json=question, headers=ALPHA).json()
    assert run["status"] == "approval_required"
    assert run["approval_summary"] and "sql" not in run
    pending = client.get("/api/agents", headers=ALPHA).json()["runs"][0]
    assert pending["approval_summary"] == run["approval_summary"]
    assert "question" not in pending
    endpoint = f"/api/agents/{run['run_id']}/approval"
    assert client.post(endpoint, json={"approve": True}, headers=BETA).status_code == 404
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: client.post(endpoint, json={"approve": True}, headers=ALPHA),
                range(2),
            )
        )
    assert sorted(result.status_code for result in results) == [200, 409]
    approved = next(result.json() for result in results if result.is_success)
    assert approved["status"] == "completed"
    assert approved["sql"]["rows"]
    assert any(step["status"] == "approved" for step in approved["trace"])


def test_deny_decision_is_audited(client):
    run = client.post(
        "/api/qa",
        json={"question": "Total sales by region", "route": "sql"},
        headers=ALPHA,
    ).json()
    endpoint = f"/api/agents/{run['run_id']}/approval"
    decision = client.post(endpoint, json={"approve": False}, headers=ALPHA).json()
    assert decision["status"] == "denied"
    assert client.post(endpoint, json={"approve": True}, headers=ALPHA).status_code == 409
    assert client.get("/api/agents", headers=ALPHA).json()["runs"][0]["trace"][-1] == {
        "agent": "Human Approval",
        "status": "denied",
        "duration_ms": 0.0,
    }


def test_validation_body_bound_and_cross_origin_guard(client):
    response = client.post(
        "/api/agents/run",
        json={"question": "Total sales", "approved": True},
        headers=ALPHA,
    )
    assert response.status_code == 422
    assert (
        client.post(
            "/api/search",
            json={"query": "a" * 40000},
            headers=ALPHA,
        ).status_code
        == 413
    )
    assert (
        client.post(
            "/api/search",
            json={"query": "valid"},
            headers={**ALPHA, "Origin": "https://foreign.example"},
        ).status_code
        == 403
    )
    assert client.get("/api/health", headers={"Host": "foreign.example"}).status_code == 400
    assert client.get("/api/evaluation", headers=ALPHA).status_code == 404


def test_streamed_body_is_bounded(client):
    response = client.post(
        "/api/search",
        content=iter([b"a" * 20_000, b"b" * 20_000]),
        headers={**ALPHA, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_demo_mode_health_and_openapi(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, allowed_hosts=("testserver",)))
    with TestClient(app) as session:
        assert not session.get("/api/health").json()["auth_required"]
        assert session.get("/api/documents").json() == {"documents": []}
        assert session.get("/api/documents", headers={"X-Workspace": "beta"}).status_code == 404
        assert session.get("/").status_code == 200
        assert session.get("/assets/styles.css").status_code == 200
        openapi = session.get("/openapi.json").json()
        assert "HTTPBearer" in openapi["components"]["securitySchemes"]
        assert "/api/agents/{run_id}/approval" in openapi["paths"]


def test_authenticated_routes_with_asgi_root_path(settings):
    with TestClient(create_app(settings), root_path="/platform") as session:
        assert session.get("/platform/api/health").status_code == 200
        assert session.get("/platform/api/documents").status_code == 401
        assert session.get("/platform/api/documents", headers=ALPHA).status_code == 200
