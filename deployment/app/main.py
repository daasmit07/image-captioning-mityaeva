import hashlib
import io
import logging
import time
from threading import Lock
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from .runtime import CaptionRuntime, preprocess
from .beam import beam_predict
from .blip_runtime import BlipRuntime

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
METHODS = {"greedy", "beam", "blip"}
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    bundle = ROOT / "bundle"
    meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in meta["sha256"].items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Model checksum mismatch: {name}")
    app.state.runtime = CaptionRuntime(bundle / "encoder.onnx", bundle / "decoder.onnx", meta)
    app.state.meta = meta
    app.state.blip = BlipRuntime()
    app.state.onnx_lock = Lock()
    try:
        yield
    finally:
        app.state.blip.close()


app = FastAPI(title="Image Captioning", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(ROOT / "templates" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "architecture": app.state.meta["architecture"],
            "format": app.state.meta["variant"], "methods": sorted(METHODS)}


def caption_bytes(data, method):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Only JPEG and PNG are supported")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image is too large")
            image.load()
            if method != "blip":
                runtime = app.state.runtime
                arr = preprocess(image, app.state.meta)
                with app.state.onnx_lock:
                    tokens = runtime.predict(arr) if method == "greedy" else beam_predict(runtime, arr)
                return " ".join(tokens)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Invalid image")

    try:
        return app.state.blip.caption(data)
    except Exception:
        logger.exception("BLIP inference failed")
        raise HTTPException(503, "BLIP недоступна. Проверьте окружение и журнал сервера.")


@app.post("/predict")
async def predict(file: UploadFile = File(...), method: str = Form("greedy")):
    try:
        data = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if method not in METHODS:
        raise HTTPException(400, "Unknown generation method")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Maximum file size is 10 MB")
    if not data:
        raise HTTPException(400, "Empty file")
    start = time.perf_counter()
    caption = await run_in_threadpool(caption_bytes, data, method)
    if method == "blip":
        architecture, variant = "BLIP", "FP32"
        label = "BLIP / Beam Search"
    else:
        architecture, variant = app.state.meta["architecture"], app.state.meta["variant"]
        label = f"ResNet18 + {architecture.upper()} / {variant} / " + ("Beam Search" if method == "beam" else "Greedy Search")
    return {"caption": caption, "architecture": architecture, "format": variant,
            "method": method, "model_label": label,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2)}
