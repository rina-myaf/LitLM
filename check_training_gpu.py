
import torch

print("CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported())

    x = torch.randn(4, 512, 512, device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = x @ x

    print("Autocast dtype:", y.dtype)
    print("Autocast test: SUCCESS")
