from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi.testclient import TestClient

from app.main import create_app


def predict(texts):
    return [{"comment": text, "label": "agreement", "score": 0.8} for text in texts]


def test_api_contract_and_metrics():
    with TestClient(create_app(predict, window_ms=1)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        response = client.post("/classify", json={"comment": "I agree."})
        assert response.status_code == 200
        assert response.json() == {"comment": "I agree.", "label": "agreement", "score": 0.8}
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "comments_classified_total 1.0" in metrics.text
        assert "batch_size_count 1.0" in metrics.text


def test_invalid_inputs_never_reach_model():
    def model(_):
        raise AssertionError("Must not run")

    with TestClient(create_app(model)) as client:
        for payload in ({}, {"comment": ""}, {"comment": "  "}, {"comment": "a" * 1001}):
            assert client.post("/classify", json=payload).status_code == 422


def test_model_error_returns_http_500():
    def model(_):
        raise RuntimeError("internal details")

    with TestClient(create_app(model, window_ms=1)) as client:
        response = client.post("/classify", json={"comment": "hello"})
        assert response.status_code == 500
        assert response.json() == {"detail": "Classification failed"}


def test_metrics_remain_available_during_inference():
    entered, release = Event(), Event()

    def model(texts):
        entered.set()
        if not release.wait(3):
            raise TimeoutError("Test did not release model")
        return predict(texts)

    with TestClient(create_app(model, window_ms=1)) as client, ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, "/classify", json={"comment": "hello"})
        assert entered.wait(1)
        try:
            assert client.get("/metrics").status_code == 200
            assert not pending.done()
        finally:
            release.set()
        assert pending.result().status_code == 200
