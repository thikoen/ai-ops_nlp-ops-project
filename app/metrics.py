from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.comments = Counter(
            "comments_classified_total", "Successfully classified comments", registry=self.registry
        )
        self.batches = Counter(
            "batches_processed_total", "Successful microbatches", registry=self.registry
        )
        self.triggers = Counter(
            "batch_triggers_total", "Batch dispatch reason", ["reason"], registry=self.registry
        )
        self.size = Histogram(
            "batch_size", "Comments per dispatched batch",
            buckets=(1, 2, 4, 8, 16, 32), registry=self.registry,
        )
        self.duration = Histogram(
            "batch_inference_duration_seconds", "Model execution time per batch",
            buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320), registry=self.registry,
        )
        self.wait = Histogram(
            "batch_wait_time_seconds", "Time from enqueue to model execution",
            buckets=(0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 180),
            registry=self.registry,
        )
        self.queue = Gauge("microbatch_queue_size", "Queued comments", registry=self.registry)
        self.labels = Counter(
            "comments_classified_by_label_total", "Successful predictions by label",
            ["label"], registry=self.registry,
        )
        self.errors = Counter(
            "batch_errors_total", "Failed model executions", registry=self.registry
        )
