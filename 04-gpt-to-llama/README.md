# 04 – GPT to Llama

stories 15M: weights from trained model, so i can skip the training part
tokinizer.model: contains rules for splitting text and how to encode/decode it


now we apply the three folwling changes which later matter for the tiny-inference project:
## The 3 swaps

- RMSNorm: is cheaper than LayerNorm: no mean subtraction, no shift.

- RoPE: rotates a query or key by an angle proportional to its position: at position 0 by 0, at position 1 by $\theta$, at position 2 by $2\theta$, and so on.

Why this encodes relative position: the dot product of two vectors only depends on the angle between them. If the query is rotated by $m\theta$ and the key by $n\theta$, the angle between them changes by $(m - n)\theta$. So the attention score depends on how far apart the two tokens are, not on where they are in absolute terms.

explain what it changes for infernece (doesnt depend on where in the text they are like in your GPT.)!!!


- SwiGLU: Project $x$ up twice, in parallel, with $W_1$ and $W_3$ (288 → 768 each).
Apply SiLU to the $W_1$ branch.
Multiply the two branches elementwise. The $W_1$ branch decides per neuron how much of the $W_3$ branch passes through, like a gate.
Project back down with $W_2$ (768 → 288). maybe draw a shceme for this instead of descibiting it via text
explain what it changes for infernece!!!



