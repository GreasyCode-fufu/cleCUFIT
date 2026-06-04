import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import utils
import rein
import dino_variant

device = 'cuda:0'
variant = dino_variant._small_variant
num_classes = 2
feat_dim = variant['embed_dim'] * 3

# Load model same as v5
dino_state_dict = torch.load('./dinov2_weights/dinov2_vits14.pth', map_location='cpu')
model = rein.ReinsDinoVisionTransformer(**variant)
model.load_state_dict(dino_state_dict, strict=False)
model.linear      = nn.Linear(feat_dim, num_classes)
model.linear_rein = nn.Linear(feat_dim, num_classes)
model.to(device)

proj_head = nn.Sequential(
    nn.Linear(feat_dim, feat_dim // 2),
    nn.ReLU(),
    nn.Linear(feat_dim // 2, 128)
).to(device)

# SupCon loss (same as v5)
def supcon_loss(feats, labels, temperature=0.07):
    B = feats.size(0)
    sim = torch.mm(feats, feats.T) / temperature
    sim_max = sim.max(dim=1, keepdim=True).values
    sim = sim - sim_max.detach()
    mask_pos = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    mask_pos.fill_diagonal_(0)
    mask_self = torch.eye(B, device=feats.device)
    exp_sim = torch.exp(sim) * (1 - mask_self)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    n_pos = mask_pos.sum(dim=1)
    valid = n_pos > 0
    mean_log_prob = (mask_pos * log_prob).sum(dim=1) / (n_pos + 1e-8)
    return -mean_log_prob[valid].mean()

# Simulate warmup forward (same logic as v5 warmup)
print("="*60)
print("DIAGNOSIS 1: WARMUP STAGE - SupCon gradient flow")
print("="*60)

# Freeze backbone params except model.linear (same as v5 warmup)
model.eval()
for n, p in model.named_parameters():
    p.requires_grad = ('linear' == n.split('.')[0] and 'linear_rein' not in n)

dummy_x = torch.randn(8, 3, 224, 224).to(device)
dummy_y = torch.tensor([0,1,0,1,0,1,0,1]).to(device)

# Warmup forward: f extracted under no_grad (backbone frozen)
with torch.no_grad():
    f = utils.extract_cle_features_no_rein(model, dummy_x)

# CE branch
out = model.linear(f)
loss_ce = F.cross_entropy(out, dummy_y)

# SupCon branch
z = F.normalize(proj_head(f), dim=1)
loss_sc = supcon_loss(z, dummy_y)

# Check: does SupCon loss have grad path to model.linear?
loss_sc.backward(retain_graph=True)

print("\n[After SupCon backward in WARMUP]")
print(f"  proj_head[0].weight.grad is None? "
      f"{proj_head[0].weight.grad is None}")
print(f"  model.linear.weight.grad is None? "
      f"{model.linear.weight.grad is None}")

# Check rein adapter grads
rein_has_grad = False
for n, p in model.named_parameters():
    if 'rein' in n.lower() and 'linear_rein' not in n and p.grad is not None:
        if p.grad.abs().sum().item() > 0:
            rein_has_grad = True
            break
print(f"  rein adapter has nonzero grad from SupCon? {rein_has_grad}")

# Clear grads
model.zero_grad()
proj_head.zero_grad()

print("\n" + "="*60)
print("DIAGNOSIS 2: CURRICULUM STAGE - SupCon gradient flow")
print("="*60)

# Unfreeze all (same as v5 curriculum)
for n, p in model.named_parameters():
    p.requires_grad = True

# Curriculum forward: f_rein extracted WITH grad (rein adapter trainable)
f_rein = utils.extract_cle_features(model, dummy_x)
z_rein = F.normalize(proj_head(f_rein), dim=1)
loss_sc_curr = supcon_loss(z_rein, dummy_y)
loss_sc_curr.backward()

print("\n[After SupCon backward in CURRICULUM]")
print(f"  proj_head[0].weight.grad is None? "
      f"{proj_head[0].weight.grad is None}")

# Check if rein adapter receives gradient from SupCon
rein_grad_sum = 0.0
rein_param_count = 0
for n, p in model.named_parameters():
    if 'rein' in n.lower() and 'linear' not in n and p.grad is not None:
        rein_grad_sum += p.grad.abs().sum().item()
        rein_param_count += 1
print(f"  rein adapter params with grad: {rein_param_count}")
print(f"  rein adapter total |grad| from SupCon: {rein_grad_sum:.6f}")
print(f"  => SupCon DOES affect rein adapter (inference path)? "
      f"{rein_grad_sum > 0}")

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)
print("If WARMUP: model.linear gets grad but rein does NOT,")
print("  and CURRICULUM: rein adapter gets nonzero grad,")
print("  then SupCon only affects inference via CURRICULUM stage.")
