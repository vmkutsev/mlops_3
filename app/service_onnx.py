from fastapi import FastAPI

from app.engines import OnnxEngine
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse


app = FastAPI(title="rubert-mini-frida onnx service")
engine = OnnxEngine.from_local_model()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/embed", response_model=EmbedResponse)
def embed(payload: EmbedRequest) -> EmbedResponse:
    return EmbedResponse(embeddings=engine.embed(payload.texts, normalize=payload.normalize))
