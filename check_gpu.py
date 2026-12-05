
import torch

print("PyTorch:", torch.__version__)
print("CUDA доступна:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Видеокарта:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    total = torch.cuda.get_device_properties(0).total_memory
    free, total_memory = torch.cuda.mem_get_info()

    print(f"Всего VRAM: {total / 1024**3:.2f} GB")
    print(f"Свободно VRAM: {free / 1024**3:.2f} GB")

    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x

    print("Тест вычислений:", y.device)
    print("GPU работает!")
else:
    print("CUDA не обнаружена!")
