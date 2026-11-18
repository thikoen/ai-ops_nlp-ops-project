import asyncio
import logging
from dataclasses import dataclass
from time import perf_counter

from app.metrics import Metrics

logger = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


class ServiceClosed(Exception):
    pass


@dataclass
class Request:
    text: str
    future: asyncio.Future
    queued_at: float


class Microbatcher:
    def __init__(self, predict, metrics: Metrics, max_size=8, window_ms=200, queue_size=64):
        if max_size < 1 or window_ms <= 0 or queue_size < 1:
            raise ValueError("Batch size, window and queue size must be positive")
        self.predict = predict
        self.metrics = metrics
        self.max_size = max_size
        self.window = window_ms / 1000
        self.queue = asyncio.Queue(maxsize=queue_size)
        self.task = None
        self.closed = True

    def start(self):
        self.closed = False
        self.task = asyncio.create_task(self._worker())

    async def submit(self, text):
        if self.closed:
            raise ServiceClosed()
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait(Request(text, future, perf_counter()))
        except asyncio.QueueFull:
            raise QueueFull() from None
        self.metrics.queue.set(self.queue.qsize())
        return await future

    async def close(self):
        self.closed = True
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        while not self.queue.empty():
            item = self.queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(ServiceClosed())
            self.queue.task_done()
        self.metrics.queue.set(0)

    async def _worker(self):
        while True:
            batch = []
            try:
                first = await self.queue.get()
                batch.append(first)
                self.metrics.queue.set(self.queue.qsize())
                deadline = first.queued_at + self.window
                while len(batch) < self.max_size:
                    # Drain existing requests even if the oldest deadline already elapsed.
                    if not self.queue.empty():
                        item = self.queue.get_nowait()
                    else:
                        remaining = deadline - perf_counter()
                        if remaining <= 0:
                            break
                        try:
                            item = await asyncio.wait_for(self.queue.get(), remaining)
                        except TimeoutError:
                            break
                    batch.append(item)
                    self.metrics.queue.set(self.queue.qsize())
                active = [item for item in batch if not item.future.cancelled()]
                if not active:
                    continue
                reason = "size" if len(batch) == self.max_size else "window"
                self.metrics.triggers.labels(reason).inc()
                self.metrics.size.observe(len(active))
                started = perf_counter()
                for item in active:
                    self.metrics.wait.observe(started - item.queued_at)
                try:
                    # Keep HTTP and /metrics responsive while the model runs.
                    results = await asyncio.to_thread(self.predict, [item.text for item in active])
                    if len(results) != len(active):
                        raise ValueError("Model returned the wrong number of results")
                except Exception as exc:
                    self.metrics.errors.inc()
                    logger.exception("Batch inference failed")
                    for item in active:
                        if not item.future.done():
                            item.future.set_exception(exc)
                else:
                    self.metrics.batches.inc()
                    self.metrics.comments.inc(len(results))
                    for item, result in zip(active, results, strict=True):
                        self.metrics.labels.labels(result["label"]).inc()
                        if not item.future.done():
                            item.future.set_result(result)
                finally:
                    self.metrics.duration.observe(perf_counter() - started)
            except asyncio.CancelledError:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(ServiceClosed())
                raise
            finally:
                for _ in batch:
                    self.queue.task_done()
