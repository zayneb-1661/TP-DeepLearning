"""Tests CPU des pertes pour l'exercice 4 (basés sur l'énoncé CI7)."""
import torch
from losses import ArcFaceHead, batch_hard_triplet

torch.manual_seed(0)
y = torch.arange(4).repeat_interleave(4)
emb = torch.randn(16, 128, requires_grad=True)
loss, active = batch_hard_triplet(emb, y)
loss.backward()
print(f"triplet aleatoire : {loss.item():.6f} | ancres actives : {active.item():.4f}")
assert torch.isfinite(loss) and torch.isfinite(emb.grad).all()

sep = torch.eye(128)[y * 10]
loss_sep, active_sep = batch_hard_triplet(sep, y)
print(f"triplet classes separees : {loss_sep.item():.6f} | actives : {active_sep.item():.4f}")
assert abs(loss_sep.item()) < 1e-6

head = ArcFaceHead(128, 4)
emb.grad = None
loss_arc = head(emb, y)
loss_arc.backward()
print(f"ArcFace : {loss_arc.item():.6f} | gradient fini : {torch.isfinite(emb.grad).all().item()}")
assert torch.isfinite(loss_arc) and torch.isfinite(emb.grad).all()
print("[OK] Tests CPU des pertes reussis")
