import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn_mask import causal_mask

class MultiHeadSelfAttention(nn.Module):
    """1.4 Multi-head attention with explicit shape tracing.
    
    Dimensions (before masking):
      x: (B, T, d_model)
      qkv: (B, T, 3*d_model)
      view: (B, T, 3, n_head, d_head) where d_head = d_model // n_head
      split: q,k,v each (B, T, n_head, d_head)
      swap: (B, n-head, T, d_head)
      scores: (B, n_head, T, T) = q @ k^T / sqrt(d_head)
      weights: (B, n_head, T, T) = softmax(scores)
      ctx: (B, n_head, T, d_head) = weights @ v
      merge: (B, T, n_head*d_head) = (B, T, d_model)
    """
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, trace_shapes: bool = True):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.d_head = d_model // n_head