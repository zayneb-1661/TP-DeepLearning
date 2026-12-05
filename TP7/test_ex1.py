"""Tests CPU pour NT-Xent, deux vues et modèle SimCLR (sans données externes)."""
import math
import torch
from PIL import Image
from common import DeuxVues, SimCLRModel, simclr_transform
from losses import nt_xent

torch.manual_seed(0)
z = torch.randn(256, 128)
same = nt_xent(z, z).item()
random = nt_xent(z, torch.randn(256, 128)).item()
collapsed = nt_xent(torch.ones(256, 128), torch.ones(256, 128)).item()
expected = math.log(511)
print(f"Vues identiques : {same:.4f}")
print(f"Vues independantes : {random:.4f}")
print(f"Toutes egales : {collapsed:.4f}, log(511) = {expected:.4f}")
assert same < random, "La perte des vues identiques devrait etre inferieure"
assert abs(collapsed - expected) < 1e-4, "Effondrement : valeur inattendue"
img = Image.new('RGB', (32, 32), (120, 80, 160))
x1, x2 = DeuxVues(simclr_transform())(img)
assert x1.shape == (3, 32, 32) and x2.shape == (3, 32, 32)
model = SimCLRModel().eval()
with torch.no_grad():
    h, proj = model(torch.stack([x1, x2]))
assert h.shape == (2, 512) and proj.shape == (2, 128)
print('Tests NT-Xent, augmentations et ResNet18 : OK')
