import os
import sys
import socket

import torch
import torchvision
import tensorboard

print("===== ENVIRONNEMENT TP7 =====")

print("Machine       :", socket.gethostname())
print("Python        :", sys.version.split()[0])
print("PyTorch       :", torch.__version__)
print("CUDA          :", torch.version.cuda)
print("Torchvision   :", torchvision.__version__)
print("TensorBoard   :", tensorboard.__version__)

print("CPU alloues   :", len(os.sched_getaffinity(0)))

print("\n===== GPU =====")

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU           :", p.name)
    print(f"Memoire CUDA  : {p.total_memory / 2**30:.2f} GiB")
    print("BF16 supporte :", torch.cuda.is_bf16_supported())
else:
    raise RuntimeError("CUDA indisponible sur ce noeud")

print("\n===== DONNEES =====")

for var in ("TP7_CIFAR", "TP7_CUB_LOCAL", "TP7_TEACHER"):
    path = os.environ.get(var, "")
    status = "OK" if os.path.exists(path) else "INTROUVABLE"
    print(f"{var:14s}: {path} -> {status}")

print("\n===== RESNET18 =====")

model = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
)

print("Poids ResNet18 pre-entraines : OK")
print("Parametres :", sum(p.numel() for p in model.parameters()))

print("\nEXERCICE 0 TERMINE")
