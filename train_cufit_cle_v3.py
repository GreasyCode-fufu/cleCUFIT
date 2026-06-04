"""
CUFIT training script for CLE - v3: GMM soft-weight curriculum
Replaces hard binary mask with GMM-based soft weights on loss distribution.
Designed for CLE images with large intra-class variance.
Usage:
  python train_cufit_cle_v3.py -g 0 -n 0.0 -s cufit_cle_v3_natural
"""
import os
import torch
import torch.nn as nn
import argparse
import timm
import numpy as np
from sklearn.mixture import GaussianMixture

import utils
import rein
import dino_variant


def train():
    import random
    import numpy as np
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

    config     = utils.read_conf('conf/cle.json')
    device     = 'cuda:' + args.gpu
    save_path  = os.path.join(config['save_path'], args.save_path)
    data_path  = config['id_dataset']
    batch_size = int(config['batch_size'])
    max_epoch  = int(config['epoch'])
    noise_rate = args.noise_rate
    num_classes = int(config['num_classes'])   # 2

    os.makedirs(save_path, exist_ok=True)

    lr_decay = [int(0.5 * max_epoch), int(0.75 * max_epoch), int(0.9 * max_epoch)]

    train_loader, valid_loader = utils.get_cle_noise_dataset(
        data_path, noise_rate=noise_rate, batch_size=batch_size
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(valid_loader)}")
    print(f"Input shape: {train_loader.dataset[0][0].shape}")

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

    # ---- Linear warmup: pretrain linear head for 5 epochs before curriculum ----
    print('\n## Linear warmup phase (5 epochs) ...')
    warmup_criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    warmup_optimizer = torch.optim.Adam(model.linear.parameters(), lr=1e-3, weight_decay=1e-5)
    model.eval()
    for n, p in model.named_parameters():
        p.requires_grad = ('linear' == n.split('.')[0] and 'linear_rein' not in n)
    for w_epoch in range(5):
        model.train()
        total, correct, total_loss = 0, 0, 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            warmup_optimizer.zero_grad()
            with torch.no_grad():
                f = utils.extract_cle_features_no_rein(model, inputs)
            out = model.linear(f)
            loss = warmup_criterion(out, targets)
            loss.backward()
            warmup_optimizer.step()
            total_loss += loss.item()
            total += targets.size(0)
            correct += out.argmax(1).eq(targets).sum().item()
        print(f'  Warmup Epoch {w_epoch}: loss={total_loss/len(train_loader):.3f} acc={correct/total:.4f}')
    # Restore all parameters to require grad
    for n, p in model.named_parameters():
        p.requires_grad = True
    print('## Linear warmup done. Starting GMM curriculum training...\n')
    # ---- End of linear warmup ----

    avg_accuracy = 0.0
    log_path = os.path.join(save_path, 'train_log.txt')

    # Early stopping based on val_auc
    early_stop_patience = 50
    best_val_auc = 0.0
    no_improve_count = 0

    # GMM soft weights: initialized to None, updated every epoch
    # Shape: [num_train_samples], value in [0,1] = prob of being clean
    gmm_weights = None   # will be set after first epoch

    for epoch in range(max_epoch):
        model.train()
        model2.train()

        total_loss = 0.0
        total = correct = correct2 = correct_linear = 0

        # ---- Collect per-sample losses for GMM update (epoch start) ----
        all_linear_losses = []   # for GMM update at epoch end
        all_rein1_losses  = []   # for model2 soft weight

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # --- Forward model1 (rein head + linear head) ---
            optimizer.zero_grad()
            f_rein  = utils.extract_cle_features(model, inputs)
            out1    = model.linear_rein(f_rein)

            with torch.no_grad():
                f_no_rein = utils.extract_cle_features_no_rein(model, inputs)
                out_lin   = model.linear(f_no_rein)

            # --- Compute per-sample losses ---
            with torch.no_grad():
                loss_lin_per_sample  = criterion(out_lin, targets)  # [B]
                loss_rein_per_sample = criterion(out1,    targets)  # [B]
                all_linear_losses.append(loss_lin_per_sample.cpu())
                all_rein1_losses.append(loss_rein_per_sample.cpu())

            # --- GMM soft weights as curriculum signal ---
            # First epoch: fall back to hard mask (GMM not yet fitted)
            if gmm_weights is None:
                with torch.no_grad():
                    w_linear = (out_lin.argmax(1) == targets).float()  # hard mask
                    w_rein1  = (out1.argmax(1)    == targets).float()  # hard mask
            else:
                # Use precomputed GMM weights for this batch
                start = batch_idx * batch_size
                end   = start + targets.size(0)
                w_linear = gmm_weights[start:end].to(device)   # soft [0,1]
                w_rein1  = gmm_weights[start:end].to(device)   # reuse linear weights

            # --- Forward model2 (rein head) ---
            f_rein2 = utils.extract_cle_features(model2, inputs)
            out2    = model2.linear_rein(f_rein2)

            # model1 loss: linear CE (always on) + soft-weighted rein CE
            loss_lin  = criterion(out_lin, targets)
            loss_rein = w_linear * criterion(out1, targets)
            loss = loss_lin.mean() + loss_rein.mean()
            loss.backward()
            optimizer.step()

            # model2 loss: soft-weighted by rein-head-1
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

            # Clean component = the one with smaller mean loss
            means = gmm.means_.flatten()
            clean_idx = int(np.argmin(means))

            # Soft weight = probability of belonging to clean component
            probs = gmm.predict_proba(all_losses_np)  # [N, 2]
            gmm_weights = torch.tensor(
                probs[:, clean_idx], dtype=torch.float32
            )

            # Log GMM stats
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

        if epoch >= max_epoch - 10:
            avg_accuracy += val_acc2

        saver.save_checkpoint(epoch, metric=val_acc2)

        # Early stopping check (based on val_auc)
        if val_auc2 > best_val_auc:
            best_val_auc = val_auc2
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop_patience:
                print(f'\n[Early Stop] val_auc not improved for '
                      f'{early_stop_patience} epochs. '
                      f'Best val_auc: {best_val_auc:.4f}. Stopping.')
                with open(log_path, 'a') as f:
                    f.write(f'EPOCH {epoch:4d} | EARLY STOPPED | '
                            f'best_val_auc={best_val_auc:.4f}\n')
                break

        log_line = (
            f'EPOCH {epoch:4d} | train_acc={train_acc:.4f} | '
            f'val_acc={val_acc2:.4f} | val_auc={val_auc2:.4f} | '
            f'val_sens={val_sens2:.4f} | val_spec={val_spec2:.4f}\n'
        )
        print(log_line, end='')
        with open(log_path, 'a') as f:
            f.write(log_line)

    avg_acc_final = avg_accuracy / 10
    print(f'\nAvg val accuracy (last 10 epochs): {avg_acc_final:.4f}')
    with open(os.path.join(save_path, 'avgacc.txt'), 'w') as f:
        f.write(str(avg_acc_final))
    # Save the random seed used for this run
    with open(os.path.join(save_path, 'seed.txt'), 'w') as f:
        f.write(str(SEED))
    print(f"[Seed Record] Saved seed={SEED} to seed.txt")


if __name__ == '__main__':
    train()
