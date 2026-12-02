import torch

obj = torch.load('04-gpt-to-llama/stories15M.pt', map_location='cpu', weights_only=False)

print(type(obj))
print(obj.keys())
print(obj['model_args'])
print(obj['iter_num'])
print(obj['best_val_loss'])
for name, tensor in obj['model'].items():
    print(name , " : " , tensor.shape)