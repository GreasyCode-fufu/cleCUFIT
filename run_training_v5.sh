#!/bin/bash
# CUFIT CLE v5: v2 features + SupCon warmup (bs=256)
cd /home/u2318483062/CUFIT
mkdir -p logs
echo "=========================================="
echo " CLE CUFIT v5 Training"
echo " Feature   : CLS + patch_mean + patch_std"
echo " Warmup    : CE + SupCon x20 epoch (bs=256, lambda=0.5)"
echo " Curriculum: CE + SupCon decay (lambda 0.3->0) x150 epoch"
echo " GPU       : 0"
echo "=========================================="
python train_cufit_cle_v5.py \
    -g 0 \
    -n 0.0 \
    -s cufit_cle_v5_planC \
    2>&1 | tee logs/cufit_cle_v5_planC.log
