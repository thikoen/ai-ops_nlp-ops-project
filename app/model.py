import os

LABELS = [
    "constructive criticism", "agreement", "sarcasm", "angry rant", "personal experience"
]
MODEL_ID = "facebook/bart-large-mnli"
MODEL_REVISION = "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"


class Classifier:
    def __init__(self):
        import torch
        from transformers import pipeline

        torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))
        self.pipeline = pipeline(
            "zero-shot-classification", model=MODEL_ID, revision=MODEL_REVISION, device=-1,
        )

    def __call__(self, comments):
        results = self.pipeline(
            comments,
            candidate_labels=LABELS,
            hypothesis_template="This comment expresses {}.",
            multi_label=False,
            batch_size=int(os.getenv("MODEL_BATCH_SIZE", "8")),
            num_workers=0,
        )
        return [
            {"comment": text, "label": result["labels"][0], "score": result["scores"][0]}
            for text, result in zip(comments, results, strict=True)
        ]
