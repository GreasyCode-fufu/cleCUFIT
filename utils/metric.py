import torch

recall_level_default = 0.95

def validation_accuracy(model, loader, device, mode = 'rein'):
    total = 0
    correct = 0
    
    def linear(model, inputs):
        f = model(inputs)
        outputs = model.linear(f)
        return outputs
    
    def rein(model, inputs):
        f = model.forward_features(inputs)
        f = f[:, 0, :]
        outputs = model.linear_rein(f)
        return outputs
    
    def no_rein(model, inputs):
        f = model.forward_features_no_rein(inputs)
        f = f[:, 0, :]
        outputs = model.linear(f)
        return outputs
    if mode == 'rein':
        out = rein
    elif mode == 'no_rein':
        out = no_rein
    else:
        out = linear

    model.eval()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = out(model, inputs)
            _, predicted = outputs.max(1)  
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
    valid_accuracy = correct/total
    return valid_accuracy

def validation_accuracy_binary(model, loader, device, mode='rein', feat_extractor=None):
    """
    Extended validation for binary classification.
    Returns accuracy, sensitivity, specificity, and AUC.
    positive class index = 1 (ImageFolder sorts alphabetically: negative=0, positive=1)
    """
    from sklearn.metrics import roc_auc_score, confusion_matrix
    import numpy as np

    all_preds  = []
    all_probs  = []
    all_labels = []

    def get_logits(model, inputs, mode):
        if feat_extractor is not None:
            # v2: use custom feature extractor (e.g. CLS + patch_mean + patch_std)
            f = feat_extractor(model, inputs)
            return model.linear_rein(f)
        if mode == 'rein':
            f = model.forward_features(inputs)
            f = f[:, 0, :]
            return model.linear_rein(f)
        elif mode == 'no_rein':
            f = model.forward_features_no_rein(inputs)
            f = f[:, 0, :]
            return model.linear(f)
        else:  # linear
            f = model(inputs)
            return model.linear(f)

    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = get_logits(model, inputs, mode)
            probs  = torch.softmax(logits, dim=1)[:, 1]   # prob of positive class
            preds  = logits.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())
            all_labels.append(targets.cpu())

    all_preds  = torch.cat(all_preds).numpy()
    all_probs  = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()

    acc = (all_preds == all_labels).mean()

    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn + 1e-8)   # recall for positive
    specificity = tn / (tn + fp + 1e-8)   # recall for negative
    ppv         = tp / (tp + fp + 1e-8)   # precision for positive
    f1          = 2 * sensitivity * ppv / (sensitivity + ppv + 1e-8)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = float('nan')

    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        balanced_accuracy_score, cohen_kappa_score,
        matthews_corrcoef
    )

    # Macro metrics
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro    = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro        = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # Weighted metrics
    precision_w = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_w    = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_w        = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # AUROC variants
    try:
        auroc          = roc_auc_score(all_labels, all_probs)
        auroc_weighted = roc_auc_score(all_labels, all_probs, average='weighted')
    except Exception:
        auroc = auroc_weighted = float('nan')

    # AUC-PR (area under precision-recall curve)
    try:
        auc_pr = average_precision_score(all_labels, all_probs)
    except Exception:
        auc_pr = float('nan')

    # Balanced accuracy
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    # Cohen's Kappa
    kappa = cohen_kappa_score(all_labels, all_preds)

    # Matthews Correlation Coefficient
    mcc = matthews_corrcoef(all_labels, all_preds)

    # Paper F1: harmonic mean of sensitivity and specificity
    paper_f1 = 2 * sensitivity * specificity / (sensitivity + specificity + 1e-8)

    return {
        'accuracy':         float(acc),
        'precision_macro':  float(precision_macro),
        'recall_macro':     float(recall_macro),
        'f1_macro':         float(f1_macro),
        'auroc':            float(auroc),
        'auroc_weighted':   float(auroc_weighted),
        'auc_pr':           float(auc_pr),
        'balanced_acc':     float(balanced_acc),
        'kappa':            float(kappa),
        'mcc':              float(mcc),
        'precision_w':      float(precision_w),
        'recall_w':         float(recall_w),
        'f1_weighted':      float(f1_w),
        'paper_f1':         float(paper_f1),
        'f1_macro2':        float(f1_macro),
        'sensitivity':      float(sensitivity),
        'specificity':      float(specificity),
        'ppv':              float(ppv),
        'confusion_matrix': cm.tolist()
    }