from fastapi.testclient import TestClient

from roamly.main import app

# The API accepts only local Host names (see roamly.web.api).
client = TestClient(app, base_url="http://127.0.0.1")


def test_health_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_other_hosts_are_refused() -> None:
    response = TestClient(app, base_url="http://evil.example").get("/health")

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_host", "message": "Only local requests are accepted."}
    }


def test_local_host_with_port_is_accepted() -> None:
    response = TestClient(app, base_url="http://localhost:8000").get("/health")

    assert response.status_code == 200


def test_hosts_a_vite_proxy_can_send() -> None:
    # Vite's proxy keeps the browser's Host (localhost:5173) by default, and sends the
    # target's Host (127.0.0.1:8000) with changeOrigin: true. Both are accepted.
    for base_url in ("http://localhost:5173", "http://127.0.0.1:8000"):
        assert TestClient(app, base_url=base_url).get("/health").status_code == 200
