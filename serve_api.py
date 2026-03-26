from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import ray
from fastapi import FastAPI
from pydantic import BaseModel, Field
from ray import serve

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from sentiment_app.core import MAX_LEN, build_service_status, classify_api_texts, display_path, get_runtime_context

runtime = get_runtime_context()
SERVICE_MAX_LEN = int(os.getenv("SENTIMENT_MAX_LEN", str(MAX_LEN)))
service_app = FastAPI(title="DistilBERT Sentiment API", version="1.0.0")
service_status = build_service_status("/")
service_labels = ["aergerlich", "freude", "normal", "angst", "luege"]


class TextBatchRequest(BaseModel):
    texts: list[str] = Field(default_factory=list, description="Texte fuer Klassifikation")


@serve.deployment
@serve.ingress(service_app)
class DistilBertSentimentService:
    @service_app.get("/health")
    def health(self):
        return {
            "status": "ok",
            "model_dir": display_path(runtime.model_save_dir),
            "model_available": (runtime.model_save_dir / "config.json").exists(),
            "max_length": SERVICE_MAX_LEN,
            "labels": service_labels,
        }

    @service_app.post("/classify")
    def classify(self, request: TextBatchRequest):
        results = classify_api_texts(request.texts, runtime, max_length=SERVICE_MAX_LEN)
        return {
            "count": len(results),
            "predictions": results,
        }


def start_sentiment_service(route_prefix: str = "/", detached: bool = False):
    status = build_service_status(route_prefix)
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    try:
        serve.shutdown()
    except Exception:
        pass
    serve.start(detached=detached)
    serve.run(DistilBertSentimentService.bind(), route_prefix=route_prefix)
    print("Serve-Endpunkte gestartet:")
    print(f"GET  {status.health_url}")
    print(f"POST {status.classify_url}")
    return status


if __name__ == "__main__":
    start_sentiment_service(route_prefix="/", detached=False)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        try:
            serve.shutdown()
        finally:
            if ray.is_initialized():
                ray.shutdown()
