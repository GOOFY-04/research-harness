"""One causal decoder for text and image patches with optional continuous visual input."""
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.GELU(),
            nn.Linear(3 * width, width),
        )

    def forward(self, hidden):
        batch, length, width = hidden.shape
        qkv = self.qkv(self.norm(hidden)).reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        hidden = hidden + self.out(attention.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.mlp(hidden)


class VisualAutoregressor(nn.Module):
    """Predict text tokens or vector-quantized patches with one shared transformer.

    Text identifiers precede the image codebook in the vocabulary. For visual
    understanding a caller can supply continuous observed patches in the same
    token positions starting immediately after the mode token. Generation uses
    the codebook for all image positions. Both paths share the patch projection,
    positional embeddings, transformer and prediction head.
    """

    def __init__(self, text_vocab, centroids, *, length, width=96, heads=4, depth=3, visual_grid=None):
        super().__init__()
        if width % heads or text_vocab < 1 or centroids.ndim != 2:
            raise ValueError("Invalid vocabulary, codebook or transformer dimensions")
        self.register_buffer("centroids", centroids.detach().clone())
        self.visual_start = text_vocab
        self.tokens = nn.Embedding(text_vocab, width)
        self.visual = nn.Linear(centroids.shape[1], width)
        self.visual_grid = visual_grid
        self.patch_side = isqrt(centroids.shape[1])
        self.observation = None
        if visual_grid is not None:
            if len(visual_grid) != 2 or min(visual_grid) < 1 or self.patch_side ** 2 != centroids.shape[1]:
                raise ValueError("A visual grid needs positive dimensions and square patches")
            self.observation = nn.Sequential(
                nn.Conv2d(1, width // 2, 3, padding=1), nn.GELU(),
                nn.Conv2d(width // 2, width, self.patch_side, stride=self.patch_side),
            )
        self.position = nn.Parameter(torch.empty(length, width))
        nn.init.normal_(self.position, std=.025)
        self.blocks = nn.Sequential(*(CausalBlock(width, heads) for _ in range(depth)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, text_vocab + len(centroids)))

    def encode_observed(self, patches):
        if self.observation is None:
            return self.visual(patches)
        batch, length, _ = patches.shape
        rows, cols = self.visual_grid
        if length != rows * cols:
            raise ValueError("Observed patch count does not match the visual grid")
        edge = self.patch_side
        pixels = patches.reshape(batch, rows, cols, edge, edge).transpose(2, 3)
        pixels = pixels.reshape(batch, 1, rows * edge, cols * edge)
        return self.observation(pixels).flatten(2).transpose(1, 2)

    def forward(self, tokens, observed_patches=None, *, return_context=False):
        if tokens.ndim != 2 or tokens.shape[1] > len(self.position):
            raise ValueError("Token inputs exceed the configured context")
        is_image = tokens >= self.visual_start
        code = (tokens - self.visual_start).clamp(min=0)
        visual = self.visual(self.centroids[code])
        context = None
        if observed_patches is not None:
            batch, count, features = observed_patches.shape
            if batch != len(tokens) or count >= tokens.shape[1] or features != self.centroids.shape[-1]:
                raise ValueError("Observed patch shape does not match the visual prefix")
            context = self.encode_observed(observed_patches)
            visual = torch.cat((visual[:, :1], context, visual[:, 1 + count:]), dim=1)
        text = self.tokens(tokens.clamp(max=self.visual_start - 1))
        embedded = torch.where(is_image[..., None], visual, text)
        logits = self.head(self.blocks(embedded + self.position[:tokens.shape[1]]))
        return (logits, context) if return_context else logits

    @torch.inference_mode()
    def decode(self, prefix, count, vocabulary, *, observed_patches=None):
        """Greedily generate a sequence constrained to a contiguous token range."""
        low, high = vocabulary
        if not 0 <= low < high <= self.head[-1].out_features:
            raise ValueError("Generated token range lies outside the vocabulary")
        result = prefix
        for _ in range(count):
            scores = self(result, observed_patches)[:, -1, low:high]
            result = torch.cat((result, (scores.argmax(-1) + low)[:, None]), dim=1)
        return result[:, prefix.shape[1]:]
