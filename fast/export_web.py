"""Put a trained model into the web page: writes assets/js/model.js and assets/js/stories.js.

    python fast/export_web.py                              # Models/<latest sherlock run>/best.pth
    python fast/export_web.py --run Models/CharGPT_...     # another run

Weights are stored as 8-bit whole numbers with one scale per row, a quarter of the size of the .pth file.
The script measures what that costs in test loss and prints it.
"""
import argparse
import base64
import json
import math
from pathlib import Path

import torch

from model import load
from train import evaluate

ROOT = Path(__file__).resolve().parent.parent


def b64(t):
    return base64.b64encode(t.contiguous().numpy().tobytes()).decode()


def pack(t):
    """8-bit rows for matrices, plain float32 for the small vectors."""
    if t.dim() == 1:
        return {"f": b64(t.float())}, t
    scale = t.abs().amax(1).clamp(min=1e-8) / 127
    q = (t / scale[:, None]).round().to(torch.int8)
    return {"s": b64(scale.float()), "q": b64(q)}, q * scale[:, None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(ROOT / "Models" / "CharGPT_sherlock_256-128C128E4L8H"))
    a = p.parse_args()
    run = Path(a.run)
    model, tok = load(run / "best.pth", run / "vocab.json")
    text = (ROOT / "data" / "sherlock.txt").read_text(encoding="utf-8")
    split = int(len(text) * 0.95)
    test = torch.tensor(tok.encode(text[split:]))
    before = evaluate(model, test, 64, 128)

    state = model.state_dict()
    packed = {}
    for key, value in state.items():
        if key != "pos_enc.pe":
            packed[key], state[key] = pack(value)
    model.load_state_dict(state)
    after = evaluate(model, test, 64, 128)
    print(f"test loss {before:.4f} -> {after:.4f} after rounding to 8 bits")

    # The learning story: what the saved snapshots write, all from the same first letters.
    log = json.loads((run / "log.json").read_text())
    per = log["steps_per_epoch"]
    losses = dict(map(tuple, log["test"]))
    points = [(int(f.stem[5:]), f) for f in run.glob("step-*.pth")] + [(int(f.stem[3:]) * per, f) for f in run.glob("ep-*.pth")]
    snaps = []
    for step, path in sorted(points):
        if path.stem.startswith("ep-") and int(path.stem[3:]) not in (4, 6, 8):
            continue
        m, _ = load(path, run / "vocab.json")
        torch.manual_seed(7)
        snaps.append({"step": step, "loss": round(losses[step], 3), "text": tok.decode(m.stream(tok.encode('\n"My dear Watson," '), 260, 0.7))})

    m = model
    data = {
        "vocab": tok.chars,
        "cfg": {"vocab": len(tok), "width": m.d_model, "context": m.context, "layers": len(m.blocks), "heads": m.heads, "ff": 4 * m.d_model},
        "tensors": packed,
        "test": round(before, 4),
        "log": {"perEpoch": per, "train": [[s, round(l, 3)] for s, l in log["train"]], "test": [[s, round(l, 3)] for s, l in log["test"]]},
        "snapshots": snaps,
        "params": sum(q.numel() for q in m.parameters()),
        "chars": len(text),
        "guess": round(math.log(len(tok)), 2),
    }
    (ROOT / "assets/js/model.js").write_text("window.CHARGPT_MODEL=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")

    # A slice for training in the browser, cut at a line end.
    small = text[:text.index("\n", 200_000) + 1]
    (ROOT / "assets/js/stories.js").write_text("window.CHARGPT_STORIES=" + json.dumps(small, ensure_ascii=False) + ";\n", encoding="utf-8")
    model.eval()
    # Numbers the JavaScript engine must reproduce (see fast/check_web.js).
    ids = tok.encode('"It is quite simple, my dear Watson," said Holmes.')
    with torch.no_grad():
        (ROOT / "fast/expected.json").write_text(json.dumps({"ids": ids, "last": model(torch.tensor([ids]))[0, -1].tolist()}))
    for f in ("model.js", "stories.js"):
        print(f, f"{(ROOT / 'assets/js' / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
