# LLM Zero to Hero

Building a language model from scratch, step by step (Based on Andrej Karpathy's [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) lecture series, with my own implementations and extensions).

## Steps

| Step | What I built |
|---|---|
| [01 · micrograd](01-micrograd) | An autograd engine that computes the forward and backward pass, like PyTorch does |
| [02 · makemore](02-makemore) | Character-level language models that generate names, as a bigram and as an MLP |
| [03 · GPT](03-gpt) | A decoder-only transformer with masked multi-head attention, trained on Shakespeare on my MacBook |
| [04 · GPT to Llama](04-gpt-to-llama) | The GPT rebuilt as a Llama, loading the pretrained weights of a 15M-parameter story model |

Each step builds on the previous one: gradients make training possible, language modeling and embeddings lead to the transformer, and the transformer becomes the Llama architecture used by most open models today. More details are in each folder's README.

## Next: tiny-inference

Step 04 is the Python reference for [tiny-inference](https://github.com/wEEsselto/tiny-inference), where I write the same model as an inference engine in C and make it faster step by step, measuring speed, memory and energy per token.
