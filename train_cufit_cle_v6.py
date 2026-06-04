"""
CUFIT training script for CLE - v6: v5 + GMM soft-weight curriculum
  - v2 features: CLS + patch_mean + patch_std (1152-dim)
  - Warmup:      20 epochs, CE + SupCon (bs=256, lambda=0.5)
  - Curriculum:  150 epochs, GMM soft-weight + SupCon decay
  GMM replaces hard binary mask with continuous clean-sample probability.
  SupCon improves feature quality → cleaner GMM loss distribution.
Usage:
  python train_cufit_cle_v6.py -g 0 -n 0.0 -s cufit_cle_v6_natural
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
import numpy as np
import argparse
import timm

import utils
import rein
import dino_variant


def train():
    import random
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',        '-g', default='0',   type=str)
    parser.add_argument('--netsize',          default='s',   type=str,
                        help='s=small, b=base, l=large')
    parser.add_argument('--save_path',  '-s',                type=str, required=True)
    parser.add_argument('--noise_rate', '-n', default=0.0,   type=float,
                        help='0.0 = use natural label noise only')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed for reproducibility')
    args = parser.parse_args()

    # Fix random seeds for reproducibility (from command line)
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Reproducibility] Random seed set to {SEED}")

    config     = utils.read_conf('conf/cle_v5.json')
    device     = 'cuda:' + args.gpu
    save_path  = os.path.join(config['save_path'], args.save_path)
    data_path  = config['id_dataset']
    batch_size = int(config['batch_size'])
    max_epoch  = int(config['epoch'])
    noise_rate = args.noise_rate
    num_classes = int(config['num_classes'])   # 2

    os.makedirs(save_path, exist_ok=True)

    lr_decay = [int(0.5 * max_epoch), int(0.75 * max_epoch), int(0.9 * max_epoch)]
    print(f"lr_decay milestones: {lr_decay}")

    train_loader, valid_loader = utils.get_cle_noise_dataset(
        data_path, noise_rate=noise_rate, batch_size=batch_size
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(valid_loader)}")
    print(f"Input shape: {train_loader.dataset[0][0].shape}")

    # Large batch loader for SupCon warmup (more negative pairs = better contrast)
    warmup_batch_size = 256
    train_loader_warmup, _ = utils.get_cle_noise_dataset(
        data_path, noise_rate=noise_rate, batch_size=warmup_batch_size
    )
    print(f"Warmup batch size: {warmup_batch_size}, "
          f"Warmup batches per epoch: {len(train_loader_warmup)}")

    # ---------- Model ----------
    if args.netsize == 's':
        model_load = dino_variant._small_dino
        variant    = dino_variant._small_variant
    elif args.netsize == 'b':
        model_load = dino_variant._base_dino
        variant    = dino_variant._base_variant
    elif args.netsize == 'l':
        model_load = dino_variant._large_dino
        variant    = dino_variant._large_variant

    # Load DINOv2 from local weights to avoid network dependency
    weights_map = {
        'dinov2_vits14': './dinov2_weights/dinov2_vits14.pth',
        'dinov2_vitb14': './dinov2_weights/dinov2_vitb14.pth',
        'dinov2_vitl14': './dinov2_weights/dinov2_vitl14.pth',
    }
    weights_path = weights_map[model_load]
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"DINOv2 weights not found at {weights_path}\n"
            f"Please run: python -c \"import torch; "
            f"torch.hub.load('facebookresearch/dinov2', '{model_load}')\""
        )
    dino_state_dict = torch.load(weights_path, map_location='cpu')
    print(f"DINOv2 weights loaded from: {weights_path}")

    model = rein.ReinsDinoVisionTransformer(**variant)
    model.load_state_dict(dino_state_dict, strict=False)
    feat_dim = variant['embed_dim'] * 3   # 384*3=1152 for DINOv2-small
    model.linear      = nn.Linear(feat_dim, num_classes)
    model.linear_rein = nn.Linear(feat_dim, num_classes)
    print(f"Feature dim: {feat_dim} (CLS + patch_mean + patch_std)")
    model.to(device)

    # model2: rein adapter 2 (final output)
    model2 = rein.ReinsDinoVisionTransformer(**variant)
    model2.load_state_dict(dino_state_dict, strict=False)
    model2.linear_rein = nn.Linear(feat_dim, num_classes)
    model2.to(device)

    # Class weights to counter imbalance: neg=4518, pos=1263, ratio=3.54:1
    class_weights = torch.tensor([1.0, 3.54], dtype=torch.float32).to(device)
    criterion  = torch.nn.CrossEntropyLoss(reduction='none', weight=class_weights)
    optimizer  = torch.optim.Adam(model.parameters(),  lr=1e-3, weight_decay=1e-5)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler  = torch.optim.lr_scheduler.MultiStepLR(optimizer,  lr_decay)
    scheduler2 = torch.optim.lr_scheduler.MultiStepLR(optimizer2, lr_decay)

    saver = timm.utils.CheckpointSaver(
        model2, optimizer2, checkpoint_dir=save_path, max_history=1
    )

    print('\n## Trainable parameters (model2):')
    for n, p in model2.named_parameters():
        if p.requires_grad:
            print(' ', n)

    # ---- SupCon Loss Definition ----
    def supcon_loss(feats, labels, temperature=0.07):
        """
        Supervised Contrastive Loss.
        Args:
            feats:  [B, D] L2-normalized features
            labels: [B]    class indices
            temperature: scalar, controls sharpness (smaller = sharper)
        Returns:
            scalar loss
        """
        B = feats.size(0)
        # Similarity matrix [B, B]
        sim = torch.mm(feats, feats.T) / temperature

        # Numerical stability
        sim_max = sim.max(dim=1, keepdim=True).values
        sim = sim - sim_max.detach()

        # Positive mask: same class, excluding self
        mask_pos = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        mask_pos.fill_diagonal_(0)

        # Exclude self from denominator
        mask_self = torch.eye(B, device=feats.device)

        # Log-softmax over all non-self pairs
        exp_sim = torch.exp(sim) * (1 - mask_self)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Mean over positive pairs only
        n_pos = mask_pos.sum(dim=1)
        # Avoid division by zero for samples with no positive pair in batch
        valid = n_pos > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=feats.device, requires_grad=True)

        mean_log_prob = (mask_pos * log_prob).sum(dim=1) / (n_pos + 1e-8)
        loss = -mean_log_prob[valid].mean()
        return loss
    # ---- End SupCon Definition ----

    # ---- Linear warmup with SupCon: pretrain LPM for 5 epochs ----
    print('\n## Linear warmup phase (20 epochs, CE + SupCon, bs=256) ...')
    warmup_criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    # Projection head for SupCon (maps 1152-dim features to 128-dim unit sphere)
    proj_head = nn.Sequential(
        nn.Linear(feat_dim, feat_dim // 2),
        nn.ReLU(),
        nn.Linear(feat_dim // 2, 128)
    ).to(device)
    supcon_lambda = 0.5   # weight of SupCon loss relative to CE loss
    warmup_optimizer = torch.optim.Adam(
        list(model.linear.parameters()) + list(proj_head.parameters()),
        lr=1e-3, weight_decay=1e-5
    )
    model.eval()
    for n, p in model.named_parameters():
        p.requires_grad = ('linear' == n.split('.')[0] and 'linear_rein' not in n)

    warmup_epochs = 20
    for w_epoch in range(warmup_epochs):
        model.train()
        proj_head.train()
        total, correct, total_loss, total_ce, total_sc = 0, 0, 0.0, 0.0, 0.0
        for inputs, targets in train_loader_warmup:
            inputs, targets = inputs.to(device), targets.to(device)
            warmup_optimizer.zero_grad()

            # Extract features (frozen backbone)
            with torch.no_grad():
                f = utils.extract_cle_features_no_rein(model, inputs)

            # CE loss (classification)
            out = model.linear(f)
            loss_ce = warmup_criterion(out, targets)

            # SupCon loss (feature space regularization)
            z = proj_head(f)                        # [B, 128]
            z = F.normalize(z, dim=1)               # L2 normalize
            loss_sc = supcon_loss(z, targets)

            # Combined loss
            loss = loss_ce + supcon_lambda * loss_sc
            loss.backward()
            warmup_optimizer.step()

            total_loss += loss.item()
            total_ce   += loss_ce.item()
            total_sc   += loss_sc.item()
            total      += targets.size(0)
            correct    += out.argmax(1).eq(targets).sum().item()

        n_batches = len(train_loader_warmup)
        print(f'  Warmup Epoch {w_epoch}: '
              f'total={total_loss/n_batches:.3f} '
              f'ce={total_ce/n_batches:.3f} '
              f'supcon={total_sc/n_batches:.3f} '
              f'acc={correct/total:.4f}')

    # Restore all parameters to require grad
    for n, p in model.named_parameters():
        p.requires_grad = True
    print('## Linear warmup (CE+SupCon) done. Starting curriculum training...\n')
    # ---- End of linear warmup ----

    avg_accuracy = 0.0
    log_path = os.path.join(save_path, 'train_log.txt')

    # Early stopping based on val_auc
    early_stop_patience = 50   # stop if val_auc doesn't improve for 50 epochs
    best_val_auc = 0.0
    no_improve_count = 0

    # Projection head for curriculum SupCon (reuse from warmup)
    supcon_lambda_start = 0.3
    # linearly decays to 0 at last epoch

    # GMM soft weights: initialized to None, updated at end of each epoch
    # Shape: [num_train_samples], value in [0,1] = prob of being clean
    gmm_weights = None   # None → use hard mask for first epoch

    for epoch in range(max_epoch):
        model.train()
        model2.train()
        proj_head.train()

        # SupCon weight: linear decay from 0.3 to 0.0
        supcon_lambda_curr = supcon_lambda_start * (1.0 - epoch / max_epoch)

        total_loss = 0.0
        total = correct = correct2 = correct_linear = 0

        # Accumulate per-sample losses for GMM update at epoch end
        all_linear_losses = []
        all_rein1_losses  = []

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # --- Forward model1 (rein head + linear head) ---
            optimizer.zero_grad()
            f_rein  = utils.extract_cle_features(model, inputs)
            out1    = model.linear_rein(f_rein)

            with torch.no_grad():
                f_no_rein = utils.extract_cle_features_no_rein(model, inputs)
                out_lin   = model.linear(f_no_rein)

            # --- Compute per-sample losses for GMM ---
            with torch.no_grad():
                loss_lin_per  = criterion(out_lin, targets)   # [B]
                loss_rein_per = criterion(out1,    targets)   # [B]
                all_linear_losses.append(loss_lin_per.cpu())
                all_rein1_losses.append(loss_rein_per.cpu())

            # --- GMM soft weights as curriculum signal ---
            if gmm_weights is None:
                # First epoch: fall back to hard mask
                with torch.no_grad():
                    w_linear = (out_lin.argmax(1) == targets).float()
                    w_rein1  = (out1.argmax(1)    == targets).float()
            else:
                # Use precomputed GMM weights for this batch
                start = batch_idx * batch_size
                end   = start + targets.size(0)
                w_linear = gmm_weights[start:end].to(device)
                w_rein1  = gmm_weights[start:end].to(device)

            # --- Forward model2 (rein head) ---
            f_rein2 = utils.extract_cle_features(model2, inputs)
            out2    = model2.linear_rein(f_rein2)

            # model1 loss: linear CE + GMM-weighted rein CE
            loss_lin  = criterion(out_lin, targets)
            loss_rein = w_linear * criterion(out1, targets)

            # Decaying SupCon on model1 features
            if supcon_lambda_curr > 0:
                z_rein = F.normalize(proj_head(f_rein), dim=1)
                loss_sc_curr = supcon_loss(z_rein, targets)
                loss = loss_lin.mean() + loss_rein.mean() + supcon_lambda_curr * loss_sc_curr
            else:
                loss = loss_lin.mean() + loss_rein.mean()

            loss.backward()
            optimizer.step()

            # model2 loss: GMM-weighted
            optimizer2.zero_grad()
            loss_rein2 = w_rein1 * criterion(out2, targets)
            loss_rein2.mean().backward()
            optimizer2.step()

            total_loss += loss.item()
            total      += targets.size(0)
            correct        += out1.argmax(1).eq(targets).sum().item()
            correct2       += out2.argmax(1).eq(targets).sum().item()
            correct_linear += out_lin.argmax(1).eq(targets).sum().item()

            print(f'\r[{batch_idx+1}/{len(train_loader)}] '
                  f'Loss:{total_loss/(batch_idx+1):.3f} '
                  f'Acc2:{100.*correct2/total:.1f}% '
                  f'Acc1:{100.*correct/total:.1f}% '
                  f'LinAcc:{100.*correct_linear/total:.1f}%', end='')

        print()
        train_acc = correct / total

        # ---- Update GMM weights using linear-head loss distribution ----
        all_losses_np = torch.cat(all_linear_losses).numpy().reshape(-1, 1)
        try:
            gmm = GaussianMixture(
                n_components=2,
                max_iter=200,
                reg_covar=1e-6,
                random_state=epoch
            )
            gmm.fit(all_losses_np)
            means     = gmm.means_.flatten()
            clean_idx = int(np.argmin(means))
            probs     = gmm.predict_proba(all_losses_np)
            gmm_weights = torch.tensor(
                probs[:, clean_idx], dtype=torch.float32
            )
            gmm_clean_mean  = float(means[clean_idx])
            gmm_noise_mean  = float(means[1 - clean_idx])
            gmm_clean_ratio = float((gmm.predict(all_losses_np) == clean_idx).mean())
            print(f'  [GMM] clean_mean={gmm_clean_mean:.4f} '
                  f'noise_mean={gmm_noise_mean:.4f} '
                  f'clean_ratio={gmm_clean_ratio:.3f} '
                  f'avg_weight={gmm_weights.mean():.3f}')
        except Exception as e:
            print(f'  [GMM] fit failed ({e}), keeping previous weights')
            if gmm_weights is None:
                gmm_weights = torch.ones(len(all_losses_np), dtype=torch.float32)

        # ---------- Validation ----------
        model.eval(); model2.eval()
        metrics2     = utils.validation_accuracy_binary(
            model2, valid_loader, device, mode='rein',
            feat_extractor=utils.extract_cle_features
        )
        val_acc2     = metrics2['accuracy']
        val_auc2     = metrics2['auroc']
        val_sens2    = metrics2['sensitivity']
        val_spec2    = metrics2['specificity']

        scheduler.step(); scheduler2.step()

        if epoch >= max_epoch - 15:
            avg_accuracy += val_acc2

        saver.save_checkpoint(epoch, metric=val_acc2)

        # Early stopping check
        if val_auc2 > best_val_auc:
            best_val_auc = val_auc2
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop_patience:
                print(f'\n[Early Stop] val_auc has not improved for '
                      f'{early_stop_patience} epochs. '
                      f'Best val_auc: {best_val_auc:.4f}. Stopping.')
                log_line = (
                    f'EPOCH {epoch:4d} | EARLY STOPPED | '
                    f'best_val_auc={best_val_auc:.4f}\n'
                )
                with open(log_path, 'a') as f:
                    f.write(log_line)
                break

        log_line = (
            f'EPOCH {epoch:4d} | train_acc={train_acc:.4f} | '
            f'val_acc={val_acc2:.4f}* | val_auc={val_auc2:.4f} | '
            f'val_sens={val_sens2:.4f} | val_spec={val_spec2:.4f} | '
            f'sc_lambda={supcon_lambda_curr:.4f} | '
            f'gmm_cr={gmm_clean_ratio if gmm_weights is not None else -1:.3f}\n'
        )
        print(log_line, end='')
        with open(log_path, 'a') as f:
            f.write(log_line)

    avg_acc_final = avg_accuracy / 15
    print(f'\nAvg val accuracy (last 15 epochs): {avg_acc_final:.4f}')
    with open(os.path.join(save_path, 'avgacc.txt'), 'w') as f:
        f.write(str(avg_acc_final))
    # Save the random seed used for this run
    with open(os.path.join(save_path, 'seed.txt'), 'w') as f:
        f.write(str(SEED))
    print(f"[Seed Record] Saved seed={SEED} to seed.txt")


if __name__ == '__main__':
    train()
