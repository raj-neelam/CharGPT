"""Write text with a trained model and show how fast it goes.

    python fast/generate.py
    python fast/generate.py --prompt "Holmes looked at me and " --letters 800 --temperature 0.6
    python fast/generate.py --weights best_model/CharGPT_256-128C128E6L8H_ep-10.pth      # an original model
"""
import argparse
import time
from pathlib import Path

import torch

from model import load

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(ROOT / "best_model" / "CharGPT_sherlock_256-128C128E4L8H.pth"))
    p.add_argument("--vocab", default=None, help="default: the .vocab.json next to the weights")
    p.add_argument("--prompt", default='"My dear Watson," ')
    p.add_argument("--letters", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()

    weights = Path(a.weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load(weights, a.vocab or weights.with_suffix("").with_name(weights.stem + ".vocab.json"), device)
    print(a.prompt, end="", flush=True)
    t = time.perf_counter()
    for token in model.stream(tok.encode(a.prompt), a.letters, a.temperature):
        print(tok.decode([token]), end="", flush=True)
    print(f"\n\n{a.letters / (time.perf_counter() - t):.0f} letters a second on {device}")


if __name__ == "__main__":
    main()
