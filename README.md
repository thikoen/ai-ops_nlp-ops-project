# 30Sekunden comment classifier

Classifies English news comments with `facebook/bart-large-mnli` using zero-shot
classification. Labels: constructive criticism, agreement, sarcasm, angry rant
and personal experience.

## Run

Requires Docker Compose. The first start downloads the model; no API key is needed.

```sh
docker compose up --build -d
docker compose logs -f classifier-service
```

Wait for `Application startup complete`. API: port **8080**, Prometheus: **9090**,
Grafana: **3000** (`admin` / `admin`). The dashboard is loaded automatically.
In Codespaces, open these ports through the Ports tab.

```sh
curl http://localhost:8080/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"I agree. Public transport should be accessible to everyone."}'
```

## Microbatching

Requests enter a queue in `app/batcher.py`. A worker processes them together when
**8 comments** have arrived or **200 ms** have passed since the oldest request.
Each result goes back to its waiting HTTP request. Inference runs in a thread so
the API remains responsive. A busy model adds waiting time beyond the batch window.
The queue is limited to 64 comments; further requests receive HTTP 429.

Configure `MAX_BATCH_SIZE` and `BATCH_WINDOW_MS` through Compose environment variables.

## Load test and monitoring

```sh
docker compose exec classifier-service python scripts/load_test.py --duration 180 --concurrency 8
```

Prometheus reads `/metrics` every five seconds. Grafana shows throughput, average
batch size, queue size, predicted labels and batch triggers. The two p95 panels
estimate the time below which 95% of batch inference times or comment waiting
times fall. Label counts show the prediction distribution, not accuracy.

## Results

Tested in Codespaces on 2026-11-18 (2 CPUs, 8 GB RAM): **9 tests passed**, Ruff clean,
**294 requests without HTTP errors**. Both batch triggers worked. With 8 concurrent
clients: **1.18 comments/s** and **7.44 s p95 response time**.
[Run details](docs/verification.json) · [Load results](docs/load-batched.json)

Sarcasm and mixed intentions are sometimes misclassified. Scores are model scores,
not verified confidence levels. The load test checks operation, not model accuracy.

![Grafana during the load test](docs/dashboard-load.jpg)

```sh
uv sync --locked
uv run pytest -q
uv run ruff check app scripts tests
```

Stop with `docker compose down`; model and monitoring data remain in Docker volumes.
