import asyncio
from time import perf_counter

import pytest

from app.batcher import Microbatcher, QueueFull, ServiceClosed
from app.metrics import Metrics


def predict(texts):
    return [{"comment": text, "label": "agreement", "score": 0.8} for text in texts]


async def test_window_dispatches_partial_batch():
    metrics = Metrics()
    batcher = Microbatcher(predict, metrics, window_ms=60)
    batcher.start()
    started = perf_counter()
    try:
        result = await asyncio.wait_for(batcher.submit("hello"), 1)
        assert result["comment"] == "hello"
        assert perf_counter() - started >= 0.05
        assert metrics.registry.get_sample_value("batch_triggers_total", {"reason": "window"}) == 1
    finally:
        await batcher.close()


async def test_full_batch_does_not_wait_for_window_and_preserves_requests():
    calls = []

    def model(texts):
        calls.append(texts)
        return predict(texts)

    metrics = Metrics()
    batcher = Microbatcher(model, metrics, max_size=3, window_ms=5000)
    batcher.start()
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(str(i)) for i in range(3))), 1
        )
        assert calls == [["0", "1", "2"]]
        assert [x["comment"] for x in results] == ["0", "1", "2"]
        assert metrics.registry.get_sample_value("batch_triggers_total", {"reason": "size"}) == 1
        assert metrics.registry.get_sample_value("comments_classified_total") == 3
        assert metrics.registry.get_sample_value("microbatch_queue_size") == 0
    finally:
        await batcher.close()


async def test_model_failure_reaches_all_requests_and_worker_recovers():
    calls = 0

    def model(texts):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("failure")
        return predict(texts)

    metrics = Metrics()
    batcher = Microbatcher(model, metrics, max_size=2, window_ms=10)
    batcher.start()
    try:
        results = await asyncio.gather(batcher.submit("a"), batcher.submit("b"), return_exceptions=True)
        assert all(isinstance(x, ValueError) for x in results)
        assert (await batcher.submit("c"))["comment"] == "c"
        assert metrics.registry.get_sample_value("batch_errors_total") == 1
        assert metrics.registry.get_sample_value("comments_classified_total") == 1
    finally:
        await batcher.close()


async def test_queue_limit_and_shutdown_release_waiters():
    batcher = Microbatcher(predict, Metrics(), queue_size=1)
    batcher.closed = False
    waiting = asyncio.create_task(batcher.submit("a"))
    await asyncio.sleep(0)
    with pytest.raises(QueueFull):
        await batcher.submit("b")
    await batcher.close()
    with pytest.raises(ServiceClosed):
        await waiting
    with pytest.raises(ServiceClosed):
        await batcher.submit("c")


async def test_cancelled_request_does_not_kill_worker():
    batcher = Microbatcher(predict, Metrics(), window_ms=20)
    batcher.start()
    try:
        request = asyncio.create_task(batcher.submit("cancel"))
        await asyncio.sleep(0)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert (await batcher.submit("next"))["comment"] == "next"
    finally:
        await batcher.close()
