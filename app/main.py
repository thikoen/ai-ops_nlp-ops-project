import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from app.batcher import Microbatcher, QueueFull, ServiceClosed
from app.metrics import Metrics
from app.model import Classifier, LABELS


class Comment(BaseModel):
    comment: str = Field(min_length=1, max_length=1000)

    @field_validator("comment")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Comment must contain text")
        return value


class Prediction(BaseModel):
    comment: str
    label: str
    score: float = Field(ge=0, le=1)


def create_app(predict=None, **batch_options):
    metrics = Metrics()
    for label in LABELS:
        metrics.labels.labels(label)

    @asynccontextmanager
    async def lifespan(app):
        classifier = predict if predict is not None else await asyncio.to_thread(Classifier)
        batcher = Microbatcher(classifier, metrics, **batch_options)
        app.state.batcher = batcher
        batcher.start()
        try:
            yield
        finally:
            await batcher.close()

    app = FastAPI(title="30Sekunden comment classifier", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint():
        return Response(generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/classify", response_model=Prediction)
    async def classify(request: Comment):
        try:
            return await app.state.batcher.submit(request.comment)
        except QueueFull:
            raise HTTPException(429, "Queue is full; retry later") from None
        except ServiceClosed:
            raise HTTPException(503, "Service is stopping") from None
        except Exception:
            raise HTTPException(500, "Classification failed") from None

    return app


app = create_app(
    max_size=int(os.getenv("MAX_BATCH_SIZE", "8")),
    window_ms=float(os.getenv("BATCH_WINDOW_MS", "200")),
    queue_size=int(os.getenv("MAX_QUEUE_SIZE", "64")),
)
