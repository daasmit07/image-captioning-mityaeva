import base64
import io
import json
import sys
from contextlib import redirect_stdout

MODEL_ID = "Salesforce/blip-image-captioning-base"
GENERATION = {"num_beams": 3, "max_new_tokens": 30, "no_repeat_ngram_size": 2}
protocol = sys.stdout


def send(value):
    print(json.dumps(value, ensure_ascii=True), file=protocol, flush=True)


try:
    with redirect_stdout(sys.stderr):
        import torch
        from PIL import Image, ImageOps
        from transformers import BlipProcessor, BlipForConditionalGeneration

        torch.set_num_threads(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = BlipProcessor.from_pretrained(MODEL_ID, use_fast=False)
        model = BlipForConditionalGeneration.from_pretrained(
            MODEL_ID, use_safetensors=True
        ).to(device).eval()
    send({"ready": True})
except Exception as exc:
    send({"error": str(exc)})
    raise

for line in sys.stdin:
    try:
        request = json.loads(line)
        data = base64.b64decode(request["image"], validate=True)
        with redirect_stdout(sys.stderr), torch.inference_mode():
            with Image.open(io.BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            output = model.generate(**inputs, **GENERATION)
            caption = processor.decode(output[0], skip_special_tokens=True).strip()
        send({"caption": caption})
    except Exception as exc:
        send({"error": str(exc)})
