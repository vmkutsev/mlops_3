from __future__ import annotations

import asyncio
from dataclasses import dataclass
from math import sqrt

from fastapi import FastAPI

from app.engines import OnnxEngine
from app.schemas import EmbedOneRequest, EmbedRequest, EmbedResponse, HealthResponse


MAX_BATCH_SIZE = 16
MAX_WAIT_MS = 10


@dataclass
class QueueItem:
    text: str
    normalize: bool
    future: asyncio.Future[list[float]]


app = FastAPI(title="rubert-mini-frida onnx dynamic batching service")
engine = OnnxEngine.from_local_model()
queue: asyncio.Queue[QueueItem] = asyncio.Queue()
worker_task: asyncio.Task | None = None


async def _worker() -> None:
    while True:
        first = await queue.get()
        batch = [first]
        deadline = asyncio.get_running_loop().time() + (MAX_WAIT_MS / 1000.0)

        while len(batch) < MAX_BATCH_SIZE:
            timeout = deadline - asyncio.get_running_loop().time()
            if timeout <= 0:
                break
            try:
                item = await asyncio.wait_for(queue.get(), timeout=timeout)
                batch.append(item)
            except asyncio.TimeoutError:
                break

        texts = [item.text for item in batch]
        result = engine.embed(texts, normalize=False)
        for item, emb in zip(batch, result):
            if item.normalize:
                denom = sqrt(sum(value * value for value in emb)) or 1.0
                emb = [value / denom for value in emb]
            if not item.future.cancelled():
                item.future.set_result(emb)


async def _enqueue(text: str, normalize: bool) -> list[float]:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[list[float]] = loop.create_future()
    await queue.put(QueueItem(text=text, normalize=normalize, future=future))
    return await future


@app.on_event("startup")
async def on_startup() -> None:
    global worker_task
    worker_task = asyncio.create_task(_worker())


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global worker_task
    if worker_task is not None:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/embed_one", response_model=EmbedResponse)
async def embed_one(payload: EmbedOneRequest) -> EmbedResponse:
    embedding = await _enqueue(payload.text, payload.normalize)
    return EmbedResponse(embeddings=[embedding])


@app.post("/embed", response_model=EmbedResponse)
async def embed(payload: EmbedRequest) -> EmbedResponse:
    tasks = [_enqueue(text, payload.normalize) for text in payload.texts]
    embeddings = await asyncio.gather(*tasks)
    return EmbedResponse(embeddings=embeddings)
