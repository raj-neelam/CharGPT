"""Train CharacterGPT with the notebook's model sizes, faster.

    python fast/train.py                       # same model as the notebook, on data/sherlock.txt
    python fast/train.py --data my_text.txt --epochs 5

The whole text sits on the device as one tensor and batches are cut out of it there, so there is no
DataLoader and no copy per step. The loss is only read back every --log-every steps, because reading it
makes the GPU stop and wait.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CharacterGPT, Tokenizer

ROOT = Path(__file__).resolve().parent.parent


def windows(starts, data, context):
    x = data[starts[:, None] + torch.arange(context + 1, device=data.device)]
    return x[:, :-1], x[:, 1:]


def rate(step, total, high, low, warmup=100):
    """Rise for the first steps, then follow a cosine down. Reaches the same loss in fewer epochs than a slow line."""
    if step < warmup:
        return high * (step + 1) / warmup
    return low + (high - low) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.inference_mode()
def evaluate(model, data, batch, stride):
    model.eval()
    starts = torch.arange(0, len(data) - model.context - 1, stride, device=data.device)
    total = 0.0
    for s in starts.split(batch):
        x, y = windows(s, data, model.context)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item() * len(s)
    model.train()
    return total / len(starts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "sherlock.txt"))
    p.add_argument("--name", default=None, help="run name; the default follows the notebook's naming")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-3, help="highest learning rate")
    p.add_argument("--lr-end", type=float, default=1e-4)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snapshots", action="store_true", help="also save weights at a few early steps (for the web page)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = Path(a.data).read_text(encoding="utf-8")
    tok = Tokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), device=device)
    split = int(len(data) * 0.95)
    train, test = data[:split], data[split:]
    stride = a.context // 2

    name = a.name or f"CharGPT_{Path(a.data).stem}_{a.context}-{stride}C{a.width}E{a.layers}L{a.heads}H"
    out = ROOT / "Models" / name
    out.mkdir(parents=True, exist_ok=True)
    tok.save(out / "vocab.json")

    model = CharacterGPT(len(tok), a.width, a.context, a.layers, a.heads, a.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, fused=device == "cuda")
    starts = torch.arange(0, len(train) - a.context - 1, stride, device=device)
    steps = len(starts) // a.batch
    print(f"{device} | {sum(q.numel() for q in model.parameters()):,} parameters | {len(text):,} characters, "
          f"{len(tok)} in the vocabulary | {steps} steps per epoch")

    log = {"steps_per_epoch": steps, "train": [], "test": [], "seconds": 0.0}
    early = {0, 50, 100, 200, 400, 800, 2000} if a.snapshots else set()

    def sample(n=300):
        s = tok.decode(model.stream(tok.encode("\n"), n))
        model.train()
        return s

    step, spent, best = 0, 0.0, float("inf")
    if 0 in early:
        torch.save(model.state_dict(), out / "step-0.pth")
        log["test"].append([0, evaluate(model, test, a.batch, stride)])
    for epoch in range(a.epochs):
        order = starts[torch.randperm(len(starts), device=device)]
        t0 = time.perf_counter()
        for b in range(steps):
            for group in opt.param_groups:
                group["lr"] = rate(step, steps * a.epochs, a.lr, a.lr_end)
            x, y = windows(order[b * a.batch:(b + 1) * a.batch], train, a.context)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % a.log_every == 0 or step == 1:
                log["train"].append([step, loss.item()])
                print(f"\repoch {epoch + 1}  step {b + 1}/{steps}  loss {log['train'][-1][1]:.3f}", end="", flush=True)
            if step in early:
                pause = time.perf_counter()
                torch.save(model.state_dict(), out / f"step-{step}.pth")
                log["test"].append([step, evaluate(model, test, a.batch, stride)])
                t0 += time.perf_counter() - pause
        if device == "cuda":
            torch.cuda.synchronize()
        took = time.perf_counter() - t0
        spent += took

        test_loss = evaluate(model, test, a.batch, stride)
        log["test"].append([step, test_loss])
        log["seconds"] = spent
        (out / "log.json").write_text(json.dumps(log))
        torch.save(model.state_dict(), out / f"ep-{epoch + 1}.pth")
        if test_loss < best:
            best = test_loss
            torch.save(model.state_dict(), out / "best.pth")
        print(f"\nepoch {epoch + 1}: test loss {test_loss:.4f}, {steps / took:.2f} steps/s\n{sample()}\n" + "-" * 50, flush=True)
    print(f"best test loss {best:.4f}, saved in {out}")


if __name__ == "__main__":
    main()
