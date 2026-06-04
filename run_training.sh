#!/bin/bash
# ===========================================
# CLE CUFIT Training Script
# Usage: bash run_training.sh
# ===========================================

cd /home/u2318483062/CUFIT

# 创建日志目录
mkdir -p logs

# 检查权重缓存
if [ ! -f "/root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth" ] && \
   [ ! -f "./dinov2_weights/dinov2_vits14.pth" ]; then
    echo "ERROR: DINOv2 weights not found. Please download first."
    exit 1
fi

echo "=========================================="
echo " CLE CUFIT Training"
echo " noise_rate : 0.0 (natural label noise)"
echo " model      : DINOv2-Small"
echo " GPU        : 0"
echo " log        : logs/cufit_cle_natural.log"
echo "=========================================="

# Note: train_cufit_cle.py includes 5-epoch linear warmup before curriculum training
python train_cufit_cle.py \
    -g 0 \
    -n 0.0 \
    -s cufit_cle_natural \
    2>&1 | tee logs/cufit_cle_natural.log
