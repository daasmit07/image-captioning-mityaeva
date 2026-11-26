import numpy as np


def beam_predict(runtime, image_array, width=3, min_words=4, alpha=0.7):
    m = runtime.meta
    features = runtime.encoder.run(None, {"image": image_array})[0]
    h = np.zeros((1, 1, m["hidden"]), dtype=np.float32)
    c = h.copy()
    bos, eos = m["bos"], m["eos"]
    # Последовательность токенов, log P, скрытое состояние, состояние ячейки.
    beams = [((bos,), 0.0, h, c)]
    completed = []

    def rank(item):
        length = max(1, len(item[0]) - 1)
        return item[1] / (((5 + length) / 6) ** alpha)

    for step in range(m["max_len"] - 1):
        candidates = []
        for ids, score, hidden, cell in beams:
            feed = {"features": features,
                    "token": np.array([[ids[-1]]], dtype=np.int64),
                    "h": hidden}
            if m["architecture"] == "lstm":
                feed["c"] = cell
            outputs = runtime.decoder.run(None, feed)
            logits = outputs[0][0].astype(np.float64)
            shifted = logits - logits.max()
            logp = shifted - np.log(np.exp(shifted).sum())
            blocked = {m["pad"], bos, m["unk"]}
            if len(ids) - 1 < min_words:
                blocked.add(eos)
            for a, b in zip(ids[1:], ids[2:]):
                if a == ids[-1]:
                    blocked.add(b)
            logp[list(blocked)] = -np.inf
            k = min(width, len(logp))
            top = np.argsort(logp)[-k:][::-1]
            for idx in top:
                if not np.isfinite(logp[idx]):
                    continue
                idx = int(idx)
                new = (ids + (idx,), score + float(logp[idx]),
                       outputs[1], outputs[2] if m["architecture"] == "lstm" else cell)
                if idx == eos:
                    completed.append(new)
                else:
                    candidates.append(new)
        if not candidates:
            break
        beams = sorted(candidates, key=rank, reverse=True)[:width]
        completed = sorted(completed, key=rank, reverse=True)[:width]
    best = max(completed or beams, key=rank)[0]
    return [m["vocab"][i] for i in best[1:] if i != eos]
