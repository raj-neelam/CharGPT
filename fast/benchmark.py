"""Check that the fast model computes the same thing as the notebook's model, then time both.

    python fast/benchmark.py

The original classes are read straight out of character_gpt.ipynb, so this always compares with the real thing.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import CharacterGPT, Tokenizer
from train import windows

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB, CONTEXT, BATCH, STEPS = 77, 256, 64, 30 if DEVICE == "cuda" else 6


def notebook():
    cells = json.loads((ROOT / "character_gpt.ipynb").read_text(encoding="utf-8"))["cells"]
    space = {}
    exec("import torch, torch.nn as nn, torch.nn.functional as F\nfrom torch.utils.data import Dataset", space)
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.lstrip().startswith("class "):
            exec(source.split("\ndiv = ")[0], space)
    return space


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def main():
    nb = notebook()
    old = nb["CharacterGPT"](VOCAB, 128, CONTEXT, 4, 8, 0.1).to(DEVICE)
    new = CharacterGPT(VOCAB).to(DEVICE)
    new.load_state_dict(old.state_dict())

    ids = torch.randint(1, VOCAB, (4, CONTEXT), device=DEVICE)
    old.eval(), new.eval()
    with torch.no_grad():
        full = old(ids)
        print(f"device: {DEVICE}")
        print(f"largest difference between the two models' outputs: {(full - new(ids)).abs().max():.1e}")
        caches = new.new_cache()
        one_by_one = torch.cat([new(ids[:1, i:i + 1], caches) for i in range(CONTEXT)], 1)
        print(f"largest difference when read one letter at a time:   {(full[:1] - one_by_one).abs().max():.1e}")

    # Training, each the way its own loop does it.
    text = (ROOT / "data" / "sherlock.txt").read_text(encoding="utf-8")
    data = Tokenizer.from_text(text).encode(text)
    old.train(), new.train()

    opt = torch.optim.Adam(old.parameters(), lr=1e-3)
    loader = iter(DataLoader(nb["Mydataset"](data, CONTEXT, CONTEXT // 2), BATCH, shuffle=True, drop_last=True))
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    for step in range(STEPS + 2):
        if step == 2:                                             # the first two steps are warm-up
            sync(); t = time.perf_counter()
        x, y = next(loader)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = loss_fn(old(x).view(-1, VOCAB), y.view(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(old.parameters(), 1.0)
        opt.step(); loss.item()
    sync(); t_old = (time.perf_counter() - t) / STEPS

    opt = torch.optim.Adam(new.parameters(), lr=1e-3, fused=DEVICE == "cuda")
    tensor = torch.tensor(data, device=DEVICE)
    starts = torch.arange(0, len(tensor) - CONTEXT - 1, CONTEXT // 2, device=DEVICE)
    order = starts[torch.randperm(len(starts), device=DEVICE)]
    for step in range(STEPS + 2):
        if step == 2:
            sync(); t = time.perf_counter()
        x, y = windows(order[step * BATCH:(step + 1) * BATCH], tensor, CONTEXT)
        loss = F.cross_entropy(new(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(new.parameters(), 1.0)
        opt.step()
    sync(); t_new = (time.perf_counter() - t) / STEPS
    print(f"training:   notebook {t_old * 1000:7.0f} ms/step   fast {t_new * 1000:7.0f} ms/step   {t_old / t_new:.1f}x")

    # Writing 512 letters, the notebook's way and the cached way.
    old.eval()
    n, ids = 512, [1]
    with torch.no_grad():
        t = time.perf_counter()
        for _ in range(n):
            logits = old(torch.tensor(ids[-CONTEXT:], device=DEVICE).unsqueeze(0))
            ids.append(torch.multinomial(F.softmax(logits[0, -1] / 0.9, -1), 1).item())
        t_old = n / (time.perf_counter() - t)
    t = time.perf_counter()
    list(new.stream([1], n))
    t_new = n / (time.perf_counter() - t)
    print(f"writing:    notebook {t_old:7.0f} letters/s  fast {t_new:7.0f} letters/s  {t_new / t_old:.1f}x")


if __name__ == "__main__":
    main()
