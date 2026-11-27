import os
import socket
import subprocess
import torch

print("===== CONFIGURATION MATERIELLE =====")
print("Job :", os.environ.get("SLURM_JOB_ID"))
print("Noeud :", socket.gethostname())
print("CPU alloues :", len(os.sched_getaffinity(0)))

print(subprocess.check_output(
    ["nvidia-smi", "-L"], text=True
))

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU :", p.name)
    print(f"Memoire CUDA : {p.total_memory / 2**30:.2f} GiB")
    print("BF16 :", torch.cuda.is_bf16_supported())

print("PyTorch :", torch.__version__)
