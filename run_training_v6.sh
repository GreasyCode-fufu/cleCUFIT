#!/bin/bash
# CUFIT CLE v6: v5 features + GMM soft-weight curriculum
cd /home/u2318483062/CUFIT
mkdir -p logs
echo "=========================================="
echo " CLE CUFIT v6 Training"
echo " Feature   : CLS + patch_mean + patch_std"
echo " Warmup    : CE + SupCon x20 epoch (bs=256)"
echo " Curriculum: GMM soft-weight + SupCon decay"
echo " GPU       : 0"
echo "=========================================="
python train_cufit_cle_v6.py \
    -g 0 \
    -n 0.0 \
    -s cufit_cle_v6_natural_run3 \
    2>&1 | tee logs/cufit_cle_v6_natural_run3.log
