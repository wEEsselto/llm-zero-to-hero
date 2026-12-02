import torch
import torch.nn as nn
from torch.nn import functional as F
from sentencepiece import SentencePieceProcessor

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

sp = SentencePieceProcessor(model_file='04-gpt-to-llama/tokenizer.model')

# =====================================================================
# MODEL
# =====================================================================

class RMSNorm(nn.Module):
    """Normalize each token's vector by its root mean square, then scale."""

    def __init__(self, n_embd):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))  # learned scale, one per dimension

    def forward(self, x):
        rms = torch.sqrt((x**2).mean(-1, keepdim=True) + eps)  # one value per token: (B, T, 1)
        return x / rms * self.weight
    
    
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
    """Llama block: RMSNorm -> attention -> add, RMSNorm -> SwiGLU -> add."""

    def __init__(self):
        super().__init__()
        self.attention_norm = RMSNorm(n_embd)
        self.attention = Attention()
        self.ffn_norm = RMSNorm(n_embd)
        self.feed_forward = FeedForward()

    def forward(self, x, cos, sin):
        x = x + self.attention(self.attention_norm(x), cos, sin)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x



class Llama(nn.Module):

    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, n_embd)
        self.layers = nn.ModuleList([Block() for _ in range(n_layer)])
        self.norm = RMSNorm(n_embd)                                   # final norm
        self.output = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying: embedding and output layer share one matrix
        self.tok_embeddings.weight = self.output.weight

        # RoPE tables, computed once. persistent=False: not part of the checkpoint
        cos, sin = precompute_rope(n_embd // n_head, block_size)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def forward(self, idx):
        x = self.tok_embeddings(idx)                     # (B, T, C), no position embedding anymore
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)   # (B, T, C)
        return self.output(self.norm(x))                 # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]   # RoPE tables and mask cover block_size positions
            logits = self(idx_cond)
            logits = logits[:, -1, :]                                # only the last position predicts the next token
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)    # greedy: always the most likely token (deterministic)
            if idx_next.item() == sp.bos_id():                       # BOS = start of a new story, so this one is over
                break
            idx = torch.cat((idx, idx_next), dim=1)
        return idx



# =====================================================================
# LOAD CHECKPOINT AND GENERATE
# =====================================================================

checkpoint = torch.load('04-gpt-to-llama/stories15M.pt', map_location='cpu', weights_only=False)
model = Llama()
model.load_state_dict(checkpoint['model'], strict=True)
model = model.to(device)
model.eval()
print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, device: {device}')

prompt = 'Once upon a time'
ids = [sp.bos_id()] + sp.encode(prompt)                        # BOS + prompt as token IDs
idx = torch.tensor([ids], dtype=torch.long, device=device)     # shape (1, T)
out = model.generate(idx, max_new_tokens=250)
print(sp.decode(out[0].tolist()))

# =====================================================================
# STORE REFERENCE DATA FOR TINYINFER (see tiny-inference repo)
# =====================================================================

# Compute the reference on the CPU in float32, the same setting the C engine will use
model = model.to('cpu')
ref_idx = torch.tensor([ids], dtype=torch.long)                    # BOS + "Once upon a time": (1, T)

with torch.no_grad():
    x = model.tok_embeddings(ref_idx)                                  # (1, T, C)
    layer0_out = model.layers[0](x, model.rope_cos, model.rope_sin)    # output of the first block: (1, T, C)
    logits = model(ref_idx)[0, -1, :]                                  # scores for the next token: (vocab_size,)
    greedy_ids = model.generate(ref_idx, max_new_tokens=50)[0, len(ids):]  # only the new tokens

reference = {
    'prompt': prompt,
    'prompt_ids': ref_idx[0],
    'layer0_out': layer0_out[0],
    'logits': logits,
    'greedy_ids': greedy_ids,
}
torch.save(reference, '04-gpt-to-llama/reference.pt')

print('\nReference data saved:')
for name, value in reference.items():
    print(f'  {name:12} {tuple(value.shape) if torch.is_tensor(value) else value}')
print('  greedy text: ', sp.decode(greedy_ids.tolist()))


