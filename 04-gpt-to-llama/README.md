# 04 – GPT to Llama

stories 15M: weights from trained model, so i can skip the training part, was trained on child stories
tokinizer.model: contains rules for splitting text and how to encode/decode it


now we apply the three folwling changes which later matter for the tiny-inference project:
## The 3 swaps comared to gpt:

- RMSNorm: is cheaper than LayerNorm: no mean subtraction, no shift.

- RoPE: rotates a query or key by an angle proportional to its position: at position 0 by 0, at position 1 by $\theta$, at position 2 by $2\theta$, and so on.

Why this encodes relative position: the dot product of two vectors only depends on the angle between them. If the query is rotated by $m\theta$ and the key by $n\theta$, the angle between them changes by $(m - n)\theta$. So the attention score depends on how far apart the two tokens are, not on where they are in absolute terms.

explain what it changes for infernece (doesnt depend on where in the text they are like in your GPT.)!!!


- SwiGLU: Project $x$ up twice, in parallel, with $W_1$ and $W_3$ (288 → 768 each).
Apply SiLU to the $W_1$ branch.
Multiply the two branches elementwise. The $W_1$ branch decides per neuron how much of the $W_3$ branch passes through, like a gate.
Project back down with $W_2$ (768 → 288). maybe draw a shceme for this instead of descibiting it via text
explain what it changes for infernece!!!


Exmaple: 
🎉 That's Llama, written from scratch, running real pretrained weights and writing a coherent story:

Once upon a time, there was a little boy named Timmy. Timmy loved to play with his rubber ball. He would bounce it up and down and all sorts of things.
One day, Timmy's ball went into a broken frame. Timmy was sad because he didn't know how to fix it. His mom saw him looking sad and asked if he needed help. Timmy said yes, and his mom helped him cut a hole in the mud so the ball could bounce again.
Timmy was so happy that his ball could bounce again. He hugged his mom and said, "Thank you for helping me to fix my ball, Mommy." From that day on, Timmy made sure to take good care of his rubber ball so it wouldn't break again. Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine with her friends. One day, Lily



