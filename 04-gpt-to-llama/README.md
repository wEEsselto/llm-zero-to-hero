# 04 · GPT to Llama

The GPT from `03-gpt`, rebuilt as a **Llama** (the architecture of most open models today). Instead of training it, I load the pretrained weights of Karpathy's `stories15M` (15M parameters, trained on short children's stories) into my own implementation.

- `stories15M.pt`: the pretrained weights ([download](https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.pt))
- `tokenizer.model`: Llama 2's tokenizer, 32,000 tokens; contains the rules to split text into tokens and back ([download](https://github.com/karpathy/llama2.c/raw/master/tokenizer.model))

```bash
# from the repository root, with both files in 04-gpt-to-llama/
python 04-gpt-to-llama/llama.py
```

This model is the Python reference for my C inference engine, [tiny-inference](https://github.com/wEEsselto/tiny-inference).

## Overview

![GPT vs. Llama](gpt_vs_llama.png)

## Three changes compared to GPT

### RMSNorm instead of LayerNorm

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \cdot w$$

Like LayerNorm, but without subtracting the mean and without the learned shift. It's cheaper and works just as well.

### RoPE instead of learned position embeddings

Instead of adding a position vector to each token, RoPE rotates the queries and keys by an angle that depends on the token's position $m$. Each head vector is split into pairs of neighboring numbers, and each pair is rotated:

$$\begin{pmatrix} x_{2i}' \\ x_{2i+1}' \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = 10000^{-2i/d}$$

**Why:** in the dot product of a query at position $m$ and a key at position $n$, only the difference $m - n$ remains. So attention depends on how far apart two tokens are, not on their absolute position, and there's no position table limited to a fixed length.

### SwiGLU instead of a ReLU feed-forward

$$\text{FFN}(x) = W_2 \cdot \big(\text{SiLU}(W_1 x) \odot W_3 x\big)$$

Two up-projections instead of one: the $W_1$ branch goes through SiLU and acts as a gate for the $W_3$ branch. To keep the number of weights the same, the hidden size shrinks from 4 × 288 = 1152 to 768.

### Smaller differences

- No biases.
- The token embedding and the output layer share one matrix (weight tying).
- One weight matrix for all heads per projection, split into heads afterwards.

## Result

Prompt: "Once upon a time", generated with greedy decoding (always the most likely token) until the story ends. Greedy decoding is deterministic, so tiny-inference has to produce exactly the same text.

```
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again, but she couldn't reach it. She felt sad.
Suddenly, a kind man came by and saw Lily. He asked her what was wrong. Lily told him about the ball. The man smiled and said, "I have a useful idea!" He took out a long stick and used it to knock the ball down. Lily was so happy! She thanked the man and they played together in the sunshine.
```

The script also saves the intermediate results of this run (computed on the CPU in float32) to `reference.pt`, as reference data for tiny-inference.

## Where the parameters sit

| Component | Parameters | Share |
|---|---|---|
| Token embedding (shared with the output layer) | 9,216,000 | 60.7% |
| Feed-forward (SwiGLU), 6 layers | 3,981,312 | 26.2% |
| Attention, 6 layers | 1,990,656 | 13.1% |
| RMSNorms | 3,744 | <0.1% |
| **Total** | **15,191,712** | |

In my GPT the embedding was only 1.5% of the parameters (65 characters × 384). Here it's 32,000 tokens × 288, while the blocks are small, so the embedding dominates.
