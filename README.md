# 30Sekunden comment classifier

CAS AI Operations project: classify English news comments with the Hugging Face
zero-shot pipeline and `facebook/bart-large-mnli`. No model training is needed.

Labels: **constructive criticism, agreement, sarcasm, angry rant, personal experience**.
The service returns the highest-scoring label and its score. Categories can overlap;
the score is not a calibrated probability that the classification is correct.

## Run

Requires Docker Compose with Linux containers and internet access for the first
model download. Python 3.12 and CPU PyTorch are installed in the image. Package
versions are locked in `uv.lock`; the model revision is pinned in `app/model.py`.

```sh
docker compose up --build -d
docker compose logs -f classifier-service
```

Wait for `Application startup complete`. The model is downloaded once into a named
volume. No API key is required. The API is at port 8080, Prometheus at 9090 and
Grafana at 3000. In Codespaces, open the privately forwarded ports in the Ports tab.

```sh
curl http://localhost:8080/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"I agree. Public transport should be accessible to everyone."}'
```

Grafana starts with its default `admin` / `admin` login. Its Prometheus data source
and **30Sekunden - Comment Inference** dashboard are provisioned automatically.
For this local demo, choose **Skip** on the initial password-change screen.

## Microbatching

`app/main.py` accepts requests and awaits individual futures. `app/batcher.py`
collects comments in an in-memory queue. It dispatches up to **8 comments** when
the oldest request's **200 ms** window expires or the batch fills, whichever comes
first. One worker calls the model with the whole list and sends each result back
to its matching request. Model execution runs in a thread so HTTP and metrics
remain responsive. Hugging Face also batches the comment/label pairs internally.

If the model is busy, requests wait longer than 200 ms; the window is not a total
response-time guarantee. The queue holds 64 waiting comments and returns HTTP 429
when full. Empty comments and inputs above 1,000 characters are rejected. Run one
Uvicorn worker so the queue, model and metrics belong to the same process.

`MAX_BATCH_SIZE` and `BATCH_WINDOW_MS` can be changed through Compose environment
variables, for example `MAX_BATCH_SIZE=1 docker compose up -d classifier-service`.

## Load test and metrics

The Python load generator sends 30 authored examples with concurrent clients:

```sh
docker compose exec classifier-service python scripts/load_test.py --duration 180 --concurrency 8
```

Prometheus scrapes `/metrics` every five seconds. Dashboard panels show:

| Metric | Meaning |
|---|---|
| Comments/sec, batches/min | Successfully completed work per time interval |
| Average batch size | Comments processed together |
| p95 model execution | Approximate 95th percentile of batch inference time |
| p95 queue wait | Approximate 95th percentile from enqueue until inference starts |
| Queue size | Comments still waiting to be collected |
| Predicted labels | Classification distribution, not accuracy |
| Batch triggers | Dispatches caused by size or elapsed window |

Latency histograms include finite buckets up to 320 seconds for inference and
180 seconds for queue wait. Percentiles are estimates from those buckets.

## Tests

```sh
uv sync --locked
uv run pytest -q
uv run ruff check app scripts tests
```

Tests cover both batch triggers, request/result matching, cancellation, bounded
queues, model errors, HTTP validation and exported metrics. Unit tests use a small
fake predictor; the Docker load test uses the actual BART model.

This is a small CPU demonstration, not an automatic moderation system. Sarcasm and
mixed intentions can be ambiguous, and no representative accuracy evaluation is
claimed. Batching adds queue latency and does not guarantee a speedup on CPU.

## Verified run

Tested in Codespaces on 2026-11-18 with 2 CPUs and 8 GB RAM. All 9 tests and Ruff
passed. The real model processed 6 single-client requests and 288 requests with
8 concurrent clients without HTTP errors. Both triggers fired: 6 window batches
and 36 full batches. The concurrent run reached **1.18 comments/second**, with
**7.44 seconds p95 response time**. This is a functional load test, not a controlled
benchmark of batching speedup.

Prometheus scraping and all 8 dashboard queries were checked independently.
See [verification](docs/verification.json), [load results](docs/load-batched.json)
and the dashboard captured during the load test:

![Grafana during the load test](docs/dashboard-load.jpg)

`docker compose down` stops the stack and retains model and monitoring volumes.
