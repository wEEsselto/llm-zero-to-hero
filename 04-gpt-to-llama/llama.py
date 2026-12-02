import torch
import torch.nn as nn
from torch.nn import functional as F

# Model configuration
vocab_size =32000
n_embd = 288      # size of each token's vector (C)
n_head = 6      # attention heads per block
n_layer = 6     # number of transformer blocks
n_hidden = 768  # feed-forward hidden size (SwiGLU)
block_size = 256  # maximum context length (T)
eps = 1e-5      # small constant in RMSNorm, avoids division by zero

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(1337)


# =====================================================================
# MODEL
# =====================================================================

class Attention(nn.Module):
    """Causal multi-head self-attention with RoPE. All heads computed at once."""

    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(n_embd, n_embd, bias=False)  # queries for all heads together
        self.wk = nn.Linear(n_embd, n_embd, bias=False)  # keys
        self.wv = nn.Linear(n_embd, n_embd, bias=False)  # values
        self.wo = nn.Linear(n_embd, n_embd, bias=False)  # output projection
        # Causal mask. persistent=False: not part of the checkpoint, so loading won't expect it
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)), persistent=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        hs = C // n_head  # head size: 48

        # Project, then split the 288 numbers into 6 heads of 48
        q = self.wq(x).view(B, T, n_head, hs)  # (B, T, H, hs)
        k = self.wk(x).view(B, T, n_head, hs)
        v = self.wv(x).view(B, T, n_head, hs)

        # Rotate queries and keys by their position (not the values)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Move heads forward, so each head is handled like a separate batch entry
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, H, T, hs)

        # The same attention as in the GPT, for all heads in parallel
        wei = q @ k.transpose(-2, -1) * hs ** -0.5                      # (B, H, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # hide the future
        wei = F.softmax(wei, dim=-1)
        out = wei @ v                                                   # (B, H, T, hs)

        # Merge the heads back into one vector per token
        out = out.transpose(1, 2).contiguous().view(B, T, C)            # (B, T, C)
        return self.wo(out)


class FeedForward(nn.Module):
    """SwiGLU: two parallel up-projections, one gates the other, then project back down."""

    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(n_embd, n_hidden, bias=False)  # up, goes through SiLU (the gate)
        self.w3 = nn.Linear(n_embd, n_hidden, bias=False)  # up, the values being gated
        self.w2 = nn.Linear(n_hidden, n_embd, bias=False)  # down, back to n_embd

    def forward(self, x):
        x= self.w2(F.silu(self.w1(x)) * self.w3(x))  # (B, T, n_embd)
        return x

class Block(nn.Module):
    """Transformer block: communication (attention), then computation (feed-forward).
    Pre-norm with residual connections: x = x + sublayer(norm(x))"""

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_head, n_embd // n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
class RMSNorm(nn.Module):
    """Normalize each token's vector by its root mean square, then scale."""

    def __init__(self, n_embd):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))  # learned scale, one per dimension

    def forward(self, x):
        rms = torch.sqrt((x**2).mean(-1, keepdim=True) + eps)  # one value per token: (B, T, 1)
        return x / rms * self.weight


class GPT(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)     # what the token is
        self.position_embedding = nn.Embedding(block_size, n_embd)  # where it is
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)              # final norm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # one score per possible next token

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_embedding(idx)                                # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=device))  # (T, C)
        x = tok + pos                                                  # (B, T, C)
        x = self.blocks(x)                                             # (B, T, C)
        logits = self.lm_head(self.ln_f(x))                            # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # The same sampling loop as in makemore: predict, sample, append, repeat
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]          # position embedding only covers block_size
            logits = self(idx_cond)
            logits = logits[:, -1, :]                # only the last position predicts the next token
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
def precompute_rope(head_size, max_len, theta=10000.0):
    """Cos and sin of the rotation angle for every position and every pair."""
    i = torch.arange(0, head_size, 2).float()       # 0, 2, 4, ..., 46
    freqs = 1.0 / (theta ** (i / head_size))        # rotation speed per pair: (hs/2,)
    pos = torch.arange(max_len).float()             # 0, 1, ..., max_len-1
    angles = torch.outer(pos, freqs)                # angle = position * speed: (max_len, hs/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Rotate each pair of neighboring numbers (0,1), (2,3), ... by its angle.
    x: (B, T, n_head, head_size), cos/sin: (max_len, head_size/2)"""
    T = x.shape[1]
    x1 = x[..., 0::2]                     # first number of each pair:  (B, T, H, hs/2)
    x2 = x[..., 1::2]                     # second number of each pair: (B, T, H, hs/2)
    cos = cos[:T][None, :, None, :]       # (1, T, 1, hs/2), broadcasts over batch and heads
    sin = sin[:T][None, :, None, :]
    out1 = x1 * cos - x2 * sin            # the 2D rotation formula from above
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)  # put the pairs back together: (B, T, H, hs)



# =====================================================================
# LOAD CHECKPOINT AND GENERATE
# =====================================================================
# TODO Part C:  build the model and load the weights
# TODO Part D:  tokenizer and generation

