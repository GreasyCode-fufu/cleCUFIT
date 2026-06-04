#!/bin/bash
# CUFIT CLE v3 Training: GMM soft-weight curriculum
# Usage: bash run_training_v3.sh

cd /home/u2318483062/CUFIT

mkdir -p logs

echo "=========================================="
echo " CLE CUFIT v3 Training"
echo " Feature  : CLS + patch_mean + patch_std"
echo " Curriculum: GMM soft-weight"
echo " noise_rate: 0.0"
echo " GPU      : 0"
echo "=========================================="

python train_cufit_cle_v3.py \
    -g 0 \
    -n 0.0 \
    -s cufit_cle_v3_natural \
    2>&1 | tee logs/cufit_cle_v3_natural.log
