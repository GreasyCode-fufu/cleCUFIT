"""
Evaluation script for CLE - v6: v5 features + GMM soft-weight curriculum
Usage:
  python test_cufit_cle_v6.py -s cufit_cle_v6_natural -g 0
"""
import os
import glob
import torch
import torch.nn as nn
import argparse
import json

import utils
import rein
import dino_variant


def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', '-s', type=str, required=True)
    parser.add_argument('--gpu',       '-g', default='0', type=str)
    parser.add_argument('--netsize',         default='s', type=str)
    args = parser.parse_args()

    config      = utils.read_conf('conf/cle.json')
    device      = 'cuda:' + args.gpu
    ckpt_dir    = os.path.join(config['save_path'], args.save_path)
    data_path   = config['id_dataset']
    num_classes = int(config['num_classes'])
    batch_size  = int(config['batch_size'])

    # Find checkpoint
    # Always use the best checkpoint (highest val metric), NOT last epoch
    best_ckpts = sorted(glob.glob(os.path.join(ckpt_dir, 'checkpoint-*.pth.tar')))
    if best_ckpts:
        ckpt_path = best_ckpts[-1]
        print(f"Using best checkpoint: {ckpt_path}")
    else:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    print(f"Loading checkpoint: {ckpt_path}")

    # Build model (model2 architecture)
    if args.netsize == 's':
        model_load = dino_variant._small_dino
        variant    = dino_variant._small_variant
    elif args.netsize == 'b':
        model_load = dino_variant._base_dino
        variant    = dino_variant._base_variant

    # Load DINOv2 from local cache to avoid network dependency
    local_weights = './dinov2_weights/dinov2_vits14.pth'
    dino_state_dict = torch.load(local_weights, map_location='cpu')
    print(f"DINOv2 weights loaded from local: {local_weights}")

    feat_dim = variant['embed_dim'] * 3   # 1152 for DINOv2-small
    model2 = rein.ReinsDinoVisionTransformer(**variant)
    model2.load_state_dict(dino_state_dict, strict=False)
    model2.linear_rein = nn.Linear(feat_dim, num_classes)
    print(f"Feature dim: {feat_dim} (CLS + patch_mean + patch_std)")
    model2.to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model2.load_state_dict(ckpt['state_dict'])
    model2.eval()
    print("Checkpoint loaded successfully.")
    # Read the seed used during training (if available)
    seed_file = os.path.join(ckpt_dir, 'seed.txt')
    if os.path.exists(seed_file):
        with open(seed_file) as f:
            train_seed = f.read().strip()
        print(f"[Seed Info] This model was trained with seed = {train_seed}")
    else:
        print(f"[Seed Info] seed.txt not found (model trained before seed logging)")

    # Use ImageNet mean/std (consistent with training normalization)
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)
    test_loader = utils.get_cle_test_loader(
        data_path, batch_size=batch_size,
        mean=IMAGENET_MEAN, std=IMAGENET_STD
    )

    # ===== Threshold optimization on validation set =====
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score

    # Load val set (same transform as test)
    val_loader = utils.get_cle_test_loader(
        data_path.replace('/test', '') if data_path.endswith('/test') else data_path,
        batch_size=batch_size, mean=IMAGENET_MEAN, std=IMAGENET_STD
    ) if False else None

    # Build val loader manually using val folder
    import torchvision
    from torchvision import transforms
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_data = torchvision.datasets.ImageFolder(data_path + '/val', val_transform)
    val_loader = torch.utils.data.DataLoader(
        val_data, batch_size=batch_size, shuffle=False,
        pin_memory=True, num_workers=4
    )

    # Collect val probabilities
    val_probs, val_labels = [], []
    model2.eval()
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            f = utils.extract_cle_features(model2, inputs)
            logits = model2.linear_rein(f)
            probs = torch.softmax(logits, dim=1)[:, 1]
            val_probs.append(probs.cpu().numpy())
            val_labels.append(targets.numpy())
    val_probs  = np.concatenate(val_probs)
    val_labels = np.concatenate(val_labels)

    # Search best threshold maximizing Youden's J (sens + spec - 1)
    best_thr, best_j = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        preds = (val_probs >= thr).astype(int)
        tp = ((preds == 1) & (val_labels == 1)).sum()
        tn = ((preds == 0) & (val_labels == 0)).sum()
        fp = ((preds == 1) & (val_labels == 0)).sum()
        fn = ((preds == 0) & (val_labels == 1)).sum()
        sens = tp / (tp + fn + 1e-8)
        spec = tn / (tn + fp + 1e-8)
        j = sens + spec - 1
        if j > best_j:
            best_j = j
            best_thr = thr
    print(f"\n[Threshold Opt] Best threshold on val = {best_thr:.3f} "
          f"(Youden's J = {best_j:.4f})")

    # ===== Evaluate on test set with optimized threshold =====
    test_probs, test_labels = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            f = utils.extract_cle_features(model2, inputs)
            logits = model2.linear_rein(f)
            probs = torch.softmax(logits, dim=1)[:, 1]
            test_probs.append(probs.cpu().numpy())
            test_labels.append(targets.numpy())
    test_probs  = np.concatenate(test_probs)
    test_labels = np.concatenate(test_labels)
    test_preds_opt = (test_probs >= best_thr).astype(int)

    # Compute metrics with optimized threshold
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, confusion_matrix,
        balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
        precision_score, recall_score, f1_score
    )
    cm_opt = confusion_matrix(test_labels, test_preds_opt)
    tn_o, fp_o, fn_o, tp_o = cm_opt.ravel()
    sens_o = tp_o / (tp_o + fn_o + 1e-8)
    spec_o = tn_o / (tn_o + fp_o + 1e-8)
    ppv_o  = tp_o / (tp_o + fp_o + 1e-8)
    auroc_o = roc_auc_score(test_labels, test_probs)
    bacc_o  = balanced_accuracy_score(test_labels, test_preds_opt)
    mcc_o   = matthews_corrcoef(test_labels, test_preds_opt)
    f1m_o   = f1_score(test_labels, test_preds_opt, average='macro', zero_division=0)
    paperf1_o = 2 * sens_o * spec_o / (sens_o + spec_o + 1e-8)

    print("\n" + "="*54)
    print("   THRESHOLD-OPTIMIZED TEST RESULTS (thr={:.3f})".format(best_thr))
    print("="*54)
    print(f"  AUROC          : {auroc_o:.4f}")
    print(f"  Sensitivity    : {sens_o:.4f}")
    print(f"  Specificity    : {spec_o:.4f}")
    print(f"  PPV            : {ppv_o:.4f}")
    print(f"  Balanced Acc   : {bacc_o:.4f}")
    print(f"  MCC            : {mcc_o:.4f}")
    print(f"  F1 (macro)     : {f1m_o:.4f}")
    print(f"  Paper F1       : {paperf1_o:.4f}")
    print(f"  Confusion: TN={tn_o} FP={fp_o} FN={fn_o} TP={tp_o}")
    print("="*54)

    # Evaluate (original 0.5 threshold, for comparison)
    metrics = utils.validation_accuracy_binary(
        model2, test_loader, device, mode='rein',
        feat_extractor=utils.extract_cle_features
    )

    cm = metrics['confusion_matrix']
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    # Get predictions for per-class analysis
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
    all_preds_np  = []
    all_probs_np  = []
    all_labels_np = []
    model2.eval()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            f = utils.extract_cle_features(model2, inputs)
            logits = model2.linear_rein(f)
            probs  = torch.softmax(logits, dim=1)[:, 1]
            preds  = logits.argmax(dim=1)
            all_preds_np.append(preds.cpu().numpy())
            all_probs_np.append(probs.cpu().numpy())
            all_labels_np.append(targets.numpy())
    all_preds_np  = np.concatenate(all_preds_np)
    all_probs_np  = np.concatenate(all_probs_np)
    all_labels_np = np.concatenate(all_labels_np)

    # Per-class AUROC / AUC-PR
    cls_aurocs, cls_aucprs = {}, {}
    for cls_idx, cls_name in enumerate(['negative', 'positive']):
        cls_probs = all_probs_np if cls_idx == 1 else 1 - all_probs_np
        cls_labels = (all_labels_np == cls_idx).astype(int)
        try:
            cls_aurocs[cls_name] = roc_auc_score(cls_labels, cls_probs)
            cls_aucprs[cls_name] = average_precision_score(cls_labels, cls_probs)
        except Exception:
            cls_aurocs[cls_name] = cls_aucprs[cls_name] = float('nan')

    # ========== Integrated Report ==========
    neg_precision = tn / (tn + fn + 1e-8)
    neg_recall    = tn / (tn + fp + 1e-8)
    neg_f1        = 2 * neg_precision * neg_recall / (neg_precision + neg_recall + 1e-8)
    pos_precision = tp / (tp + fp + 1e-8)
    pos_recall    = tp / (tp + fn + 1e-8)
    pos_f1        = 2 * pos_precision * pos_recall / (pos_precision + pos_recall + 1e-8)
    neg_n = tn + fp
    pos_n = fn + tp
    npv   = tn / (tn + fn + 1e-8)

    def p(line):
        print(line)

    HR  = "+--------------------------------------------------------------+"
    BL  = "|                                                              |"
    SEP = "|--------------------------------------------------------------|"

    print()
    p(HR)
    p("|       CLE v6 TEST SET EVALUATION RESULTS                    |")
    p(HR)

    # --- Section 1: Per-class ---
    p(BL)
    p("| Per-Class Metrics                                            |")
    p(SEP)
    p("| Class                  Prec   Recall       F1   AUROC  AUCPR |")
    p(SEP)
    p("| Negative (n={:<5})   {:.4f}   {:.4f}   {:.4f}  {:.4f} {:.4f} |".format(
        neg_n, neg_precision, neg_recall, neg_f1,
        cls_aurocs['negative'], cls_aucprs['negative']))
    p("| Positive (n={:<5})   {:.4f}   {:.4f}   {:.4f}  {:.4f} {:.4f} |".format(
        pos_n, pos_precision, pos_recall, pos_f1,
        cls_aurocs['positive'], cls_aucprs['positive']))
    p(SEP)

    # --- Section 2: Confusion Matrix ---
    p(BL)
    p("| Confusion Matrix                                             |")
    p(SEP)
    p("|                       Pred Neg    Pred Pos                   |")
    p(SEP)
    p("| Actual Neg (n={:<5})     {:<6}       {:<6}                 |".format(neg_n, tn, fp))
    p("| Actual Pos (n={:<5})     {:<6}       {:<6}                 |".format(pos_n, fn, tp))
    p(SEP)

    # --- Section 3: Clinical ---
    p(BL)
    p("| Clinical Metrics                                             |")
    p(SEP)
    p("| Sensitivity  (TP/(TP+FN))                          {:.4f}    |".format(metrics['sensitivity']))
    p("| Specificity  (TN/(TN+FP))                          {:.4f}    |".format(metrics['specificity']))
    p("| PPV          (TP/(TP+FP))                          {:.4f}    |".format(metrics['ppv']))
    p("| NPV          (TN/(TN+FN))                          {:.4f}    |".format(npv))
    p(SEP)

    # --- Section 4: Summary ---
    p(BL)
    p("| Summary Metrics                                              |")
    p(SEP)
    p("| Accuracy                                           {:.4f}    |".format(metrics['accuracy']))
    p("| Precision (macro)                                  {:.4f}    |".format(metrics['precision_macro']))
    p("| Recall (macro)                                     {:.4f}    |".format(metrics['recall_macro']))
    p("| F1 (macro)                                         {:.4f}    |".format(metrics['f1_macro']))
    p("| AUROC                                              {:.4f}    |".format(metrics['auroc']))
    p("| AUROC (weighted)                                   {:.4f}    |".format(metrics['auroc_weighted']))
    p("| AUC-PR (positive class)                            {:.4f}    |".format(metrics['auc_pr']))
    p("| Balanced Accuracy                                  {:.4f}    |".format(metrics['balanced_acc']))
    p("| Cohen's Kappa                                      {:.4f}    |".format(metrics['kappa']))
    p("| MCC                                                {:.4f}    |".format(metrics['mcc']))
    p("| W-Precision                                        {:.4f}    |".format(metrics['precision_w']))
    p("| W-Recall                                           {:.4f}    |".format(metrics['recall_w']))
    p("| W-F1 (sklearn)                                     {:.4f}    |".format(metrics['f1_weighted']))
    p("| Paper F1 (harm mean Sns+Spc)                       {:.4f}    |".format(metrics['paper_f1']))
    p("| Macro F1                                           {:.4f}    |".format(metrics['f1_macro']))
    p(HR)
    print()

    # Save per-class report to metrics dict
    metrics['per_class_report'] = classification_report(
        all_labels_np, all_preds_np,
        target_names=['negative', 'positive'],
        digits=4,
        output_dict=True
    )

    # Save results
    result_path = os.path.join(ckpt_dir, 'test_results.json')
    with open(result_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to: {result_path}")


if __name__ == '__main__':
    evaluate()
