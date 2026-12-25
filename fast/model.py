"""The same CharacterGPT as character_gpt.ipynb, written to run faster.

Nothing about the maths changes: post-norm blocks, sinusoidal positions, GELU, the same sizes.
The parameter names are the same too, so weights saved by the notebook load here and the other way round.

What is faster:
  * attention uses PyTorch's fused kernel. The notebook's nn.MultiheadAttention call also builds
    and returns the full attention map on every step, and the mask is rebuilt every time.
  * dropout moved from the attention map (256 x 256 random numbers per head) to the output of each
    sub-layer, where GPT-1 and GPT-2 also have it. It only acts during training.
  * generation keeps the keys and values of the letters it has already read (a KV cache),
    so each new letter costs one letter of work instead of up to 256.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tokenizer:
    """One number per character. Sorted, so the numbering is the same on every run."""

    def __init__(self, chars):
        self.chars = ["~"] + [c for c in chars if c != "~"]       # 0 is the padding slot, as in the notebook
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, context):
        super().__init__()
        position = torch.arange(context).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(context, d_model)
        pe[:, 0::2] = torch.sin(position * freq)
        pe[:, 1::2] = torch.cos(position * freq)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x, start=0):
        return x + self.pe[:, start:start + x.size(1)]


class _Attention(nn.Module):
    """Holds its weights under the names nn.MultiheadAttention uses."""

    def __init__(self, d_model, heads):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = (F.linear(x, self.in_proj_weight, self.in_proj_bias)
                   .view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4))
        if cache is not None:
            k, v = cache.add(k, v)
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=T > 1)                                      # one new letter may look at everything before it
        return self.out_proj(out.transpose(1, 2).reshape(B, T, C))


class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.mha = _Attention(d_model, heads)

    def forward(self, x, cache=None):
        return self.mha(x, cache)


class GptBlock(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.mmha = MaskedMultiHeadAttention(d_model, heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        x = self.norm1(x + self.drop(self.mmha(x, cache)))
        return self.norm2(x + self.drop(self.feedforward(x)))


class _LayerCache:
    def __init__(self, heads, context, head_dim, like):
        shape = (1, heads, context, head_dim)
        self.k, self.v = like.new_zeros(shape), like.new_zeros(shape)
        self.used = 0

    def add(self, k, v):
        end = self.used + k.size(2)
        self.k[:, :, self.used:end], self.v[:, :, self.used:end] = k, v
        self.used = end
        return self.k[:, :, :end], self.v[:, :, :end]


class CharacterGPT(nn.Module):
    def __init__(self, vocab, d_model=128, context=256, layers=4, heads=8, dropout=0.1):
        super().__init__()
        self.context, self.heads, self.d_model = context, heads, d_model
        self.embeding = nn.Embedding(vocab, d_model)              # spelling kept: saved weights use this name
        self.pos_enc = PositionalEncoding(d_model, context)
        self.blocks = nn.ModuleList(GptBlock(d_model, heads, dropout) for _ in range(layers))
        self.unembed = nn.Linear(d_model, vocab)

    def forward(self, ids, caches=None):
        start = caches[0].used if caches else 0
        x = self.pos_enc(self.embeding(ids), start)
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches else None)
        return self.unembed(x)

    def new_cache(self):
        like = self.unembed.weight
        return [_LayerCache(self.heads, self.context, self.d_model // self.heads, like) for _ in self.blocks]

    @torch.inference_mode()
    def stream(self, ids, count, temperature=0.9):
        """Yield `count` new token ids, one at a time."""
        self.eval()
        device = self.unembed.weight.device
        ids = list(ids) or [0]
        caches, pending = self.new_cache(), ids[-self.context:]
        for _ in range(count):
            if caches[0].used + len(pending) > self.context:
                # The window is full. Positions are absolute, so start again from the newest half.
                caches, pending = self.new_cache(), ids[-(self.context // 2):]
            logits = self(torch.tensor([pending], device=device), caches)[0, -1]
            token = torch.multinomial(F.softmax(logits / temperature, -1), 1).item()
            ids.append(token)
            pending = [token]
            yield token


def load(weights, vocab, device="cpu"):
    """Rebuild a model from a saved state_dict; its sizes are read from the weights themselves."""
    state = torch.load(weights, map_location=device, weights_only=True)
    tok = Tokenizer.load(vocab)
    layers = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    size, d_model = state["embeding.weight"].shape
    # Heads cannot be read from the weights. Every model in this project uses 8.
    model = CharacterGPT(size, d_model, state["pos_enc.pe"].size(1), layers, heads=8)
    for i, block in enumerate(model.blocks):                      # earlier experiments used other feed-forward shapes
        widths = [v for k, v in state.items() if k.startswith(f"blocks.{i}.feedforward.") and v.dim() == 2]
        steps = [m for w in widths for m in (nn.Linear(w.size(1), w.size(0)), nn.GELU())]
        block.feedforward = nn.Sequential(*steps[:-1])
    model.load_state_dict(state)
    return model.to(device).eval(), tok
