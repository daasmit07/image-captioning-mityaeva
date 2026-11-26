import json
import re
import time
import hashlib
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import BlipProcessor, BlipForConditionalGeneration

DATA = Path("data/dataset")
BASE = Path("docs/generation_experiment/predictions.json")
OUT = Path("docs/blip_experiment")
OUT.mkdir(parents=True, exist_ok=True)

rows = json.loads((DATA / "annotations.json").read_text(encoding="utf-8"))
val = [r for r in rows if r["split"] == "dev"]
baseline = json.loads(BASE.read_text(encoding="utf-8"))
by_image = {r["image"]: r for r in baseline}
assert len(val) == len(by_image) == 600
assert all(by_image[r["image"]]["references"] == r["captions"] for r in val)
assert all((DATA / r["image"]).is_file() for r in val)
print("Валидационная выборка:", len(val))

MODEL_ID = "Salesforce/blip-image-captioning-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
processor = BlipProcessor.from_pretrained(MODEL_ID, use_fast=False)
model = BlipForConditionalGeneration.from_pretrained(
    MODEL_ID, use_safetensors=True
).to(DEVICE).eval()
generation = {"num_beams": 3, "max_new_tokens": 30, "no_repeat_ngram_size": 2}
print("Устройство:", DEVICE)
print("Параметров:", sum(p.numel() for p in model.parameters()))

@torch.inference_mode()
def describe(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    output = model.generate(**inputs, **generation)
    return processor.decode(output[0], skip_special_tokens=True).strip()

signature = hashlib.sha256(json.dumps({
    "model": MODEL_ID,
    "revision": getattr(model.config, "_commit_hash", None),
    "generation": generation,
    "device": str(DEVICE),
    "torch": str(torch.__version__),
    "validation": val
}, sort_keys=True).encode()).hexdigest()[:16]
cache = OUT / f"predictions_{signature}.json"
saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

for number, r in enumerate(val, 1):
    if number == 1 or number % 10 == 0 or number == len(val):
        print(f"BLIP: {number}/{len(val)}", flush=True)
    name = r["image"]
    if name in saved:
        continue
    start = time.perf_counter()
    caption = describe(DATA / name)
    saved[name] = {"caption": caption, "seconds": time.perf_counter() - start}
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    temp.replace(cache)

assert all(r["image"] in saved for r in val)
print("Обработано:", len(val))

(OUT / "completed_predictions.json").write_text(json.dumps({"signature": signature, "predictions": saved}, ensure_ascii=False), encoding="utf-8")
