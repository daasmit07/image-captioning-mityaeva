import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def preprocess(image, meta):
    image = ImageOps.exif_transpose(image).convert("RGB")
    size = meta["image_size"]
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.array(meta["mean"], dtype=np.float32)) / np.array(meta["std"], dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


class CaptionRuntime:
    def __init__(self, encoder_path, decoder_path, meta, threads=1):
        self.meta = meta
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(encoder_path), options, providers=providers)
        self.decoder = ort.InferenceSession(str(decoder_path), options, providers=providers)

    def predict(self, image):
        meta = self.meta
        features = self.encoder.run(None, {"image": image})[0]
        h = np.zeros((1, 1, meta["hidden"]), dtype=np.float32)
        c = h.copy()
        token = np.array([[meta["bos"]]], dtype=np.int64)
        words = []
        for _ in range(meta["max_len"] - 1):
            feed = {"features": features, "token": token, "h": h}
            if meta["architecture"] == "lstm":
                feed["c"] = c
            outputs = self.decoder.run(None, feed)
            logits, h = outputs[:2]
            if meta["architecture"] == "lstm":
                c = outputs[2]
            logits[0, [meta["pad"], meta["bos"]]] = -np.inf
            idx = int(logits[0].argmax())
            if idx == meta["eos"]:
                break
            words.append(meta["vocab"][idx])
            token = np.array([[idx]], dtype=np.int64)
        return words

    def caption(self, image):
        return " ".join(self.predict(preprocess(image, self.meta)))
