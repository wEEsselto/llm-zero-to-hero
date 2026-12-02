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

class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "what am I looking for?"
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "what do I contain?"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "what I pass on"
        # Lower-triangular mask: a token may only look at itself and earlier tokens
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)  # (B, T, hs)
        k = self.key(x)    # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        # Attention scores: how much each token attends to each other token.
        # Scaled by 1/sqrt(hs) so softmax doesn't saturate
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5           # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # hide the future
        wei = F.softmax(wei, dim=-1)                                   # each row sums to 1

        return wei @ v  # weighted sum of the values: (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Several heads in parallel, outputs concatenated and projected back to n_embd."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        return self.proj(out)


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


# =====================================================================
# LOAD CHECKPOINT AND GENERATE
# =====================================================================
# TODO Part C:  build the model and load the weights
# TODO Part D:  tokenizer and generation

