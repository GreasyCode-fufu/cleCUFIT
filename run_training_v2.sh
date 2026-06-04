#!/bin/bash
# CUFIT CLE v2 Training: enriched features (CLS + patch_mean + patch_std)
# Usage: bash run_training_v2.sh

cd /home/u2318483062/CUFIT

if [ ! -f "./dinov2_weights/dinov2_vits14.pth" ] && \
   [ ! -f "/root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth" ]; then
    echo "ERROR: DINOv2 weights not found."
    exit 1
fi

mkdir -p logs

echo "=========================================="
echo " CLE CUFIT v2 Training"
echo " Feature: CLS + patch_mean + patch_std"
echo " noise_rate : 0.0"
echo " model      : DINOv2-Small"
echo " GPU        : 0"
echo " log        : logs/cufit_cle_v2_natural.log"
echo "=========================================="

python train_cufit_cle_v2.py \
    -g 0 \
    -n 0.0 \
    -s cufit_cle_v2_natural_run1 \
    2>&1 | tee logs/cufit_cle_v2_natural.log
