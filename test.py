import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Current device:", torch.cuda.current_device())
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Number of GPUs:", torch.cuda.device_count())
    # Optional: Check memory usage
    print("Allocated memory (MB):", torch.cuda.memory_allocated() / 1024**2)