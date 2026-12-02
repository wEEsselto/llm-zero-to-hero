# 04 – GPT to Llama

stories 15M: weights from trained model, so i can skip the training part
tokinizer.model: contains rules for splitting text and how to encode/decode it



## The 3 swaps

- RMSNorm: fomrula  and (B, T, 1) comapred to .. in gpt 3

- RoPE

- SwiGLU: Project $x$ up twice, in parallel, with $W_1$ and $W_3$ (288 → 768 each).
Apply SiLU to the $W_1$ branch.
Multiply the two branches elementwise. The $W_1$ branch decides per neuron how much of the $W_3$ branch passes through, like a gate.
Project back down with $W_2$ (768 → 288). maybe draw a shceme for this instead of descibiting it via text


