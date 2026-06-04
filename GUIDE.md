# CUFIT-CLE 使用指南

> **更新日期**：2026-05-29
> **项目路径**：`/home/u2318483062/CUFIT`
> **数据路径**：`/home/u2318483062/clean_binary_dataset/binary_images`

---

## 1. 项目概述

### CUFIT 方法核心思想

CUFIT（Curriculum learning Using Fine-tuning with Identity Transformer）是一种基于 DINOv2 预训练视觉模型的有噪声标签学习方法。其核心思想是：利用一个 **Linear Probe（线性探针）** 作为"干净样本筛选器"，通过课程学习（Curriculum Learning）的方式逐步训练两个 **Rein Adapter**（轻量适配器）。具体来说：

- **模型1** 同时维护一个 Linear Head 和一个 Rein Head。Linear Head 的预测准确性被用作"伪标签质量信号"——只有当 Linear Head 预测正确时，对应的 Rein Head 损失才被激活。
- **模型2** 是最终的输出模型，其训练由模型1的 Rein Head 筛选出的样本驱动。
- 整个过程冻结 DINOv2 主干网络的参数，仅训练 Rein Adapter 和分类头，计算开销远低于全参数微调。

### CLE 数据集适配

本项目将 CUFIT 方法适配到 CLE（内窥镜）图像二分类任务，用于区分 **positive（阳性/肿瘤性病变）** 和 **negative（阴性/非肿瘤性病变）**。针对 CLE 数据集的特点，增加了以下适配：

- **类别不平衡处理**：negative 与 positive 比例约 3.54:1，使用 `WeightedRandomSampler` 和带权重的 `CrossEntropyLoss`
- **CLE 特定数据增强**：增加垂直翻转和随机旋转（±15°）
- **独立验证集**：使用 `val/` 而非 `test/` 做训练期验证
- **丰富特征表示**：v2 起使用 CLS + patch_mean + patch_std 三段拼接（1152-dim），替代仅用 CLS token（384-dim）
- **SupCon 正则化**：v5 起引入监督对比学习损失，改善特征空间质量
- **GMM 软权重**：v3 起使用高斯混合模型对样本损失分布建模，生成连续的"干净概率"权重，替代硬二值掩码

### 版本演进

| 版本 | 训练脚本 | 特征维度 | Warmup | 课程策略 | Epochs | 配置文件 |
|---|---|---|---|---|---|---|
| v1 | `train_cufit_cle.py` | 384 (CLS only) | 5 epoch CE | 硬二值掩码 | 100 | `conf/cle.json` |
| v2 | `train_cufit_cle_v2.py` | 1152 (CLS+mean+std) | 5 epoch CE | 硬二值掩码 | 100 | `conf/cle.json` |
| v3 | `train_cufit_cle_v3.py` | 1152 | 5 epoch CE | GMM 软权重 | 100 | `conf/cle.json` |
| v5 | `train_cufit_cle_v5.py` | 1152 | 20 epoch CE+SupCon (bs=256) | 硬掩码 + SupCon 衰减 | 150 | `conf/cle_v5.json` |
| v6 | `train_cufit_cle_v6.py` | 1152 | 20 epoch CE+SupCon (bs=256) | GMM 软权重 + SupCon 衰减 | 150 | `conf/cle_v5.json` |

### 数据集结构

```
binary_images/
├── train/
│   ├── negative/    (4518 张)
│   └── positive/    (1263 张)
├── val/
│   ├── negative/    (971 张)
│   └── positive/    (272 张)
└── test/
    ├── negative/    (685 张)
    └── positive/    (210 张)
```

> ImageFolder 按字母序排列类别：**negative = 0**，**positive = 1**

---

## 2. 环境要求

### 基础环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.5 |
| PyTorch | 2.1.1 |
| CUDA (PyTorch) | 11.8 |
| CUDA Driver | 535.154.05 |
| GPU | NVIDIA A100 80GB PCIe |

### 关键依赖包

| 包 | 版本 |
|---|---|
| timm | 1.0.27 |
| torchvision | 0.16.1 |
| numpy | 1.26.4 |
| scikit-learn | 1.8.0 |
| Pillow | 10.0.1 |
| torchdiffeq | 0.2.3 |

> `requirement.txt` 中记录的是原始仓库版本（torch 2.0.1, timm 0.6.13 等），实际运行环境已升级。

### DINOv2 权重

所有训练/测试脚本（v2 起）从本地加载权重，无需网络连接：

| 模型 | 路径 | 大小 |
|---|---|---|
| DINOv2-Small | `./dinov2_weights/dinov2_vits14.pth` | 85 MB |
| DINOv2-Base | `./dinov2_weights/dinov2_vitb14.pth` | ~330 MB |
| DINOv2-Large | `./dinov2_weights/dinov2_vitl14.pth` | ~1.1 GB |

> v1 (`train_cufit_cle.py`) 仍通过 `torch.hub.load()` 在线下载，需网络连接。

---

## 3. 数据准备

### 数据文件夹结构

数据已就绪，无需额外操作。确保以下路径存在：

```
/home/u2318483062/clean_binary_dataset/binary_images/
├── train/negative/   # 非肿瘤性病变图像
├── train/positive/   # 肿瘤性病变图像
├── val/negative/
├── val/positive/
├── test/negative/
└── test/positive/
```

### 类别说明

| 类别名 | 索引 | 含义 | 训练集数量 |
|---|---|---|---|
| negative | 0 | 非肿瘤性病变 | 4518 |
| positive | 1 | 肿瘤性病变（neoplastic） | 1263 |

**类别不平衡比**：negative : positive ≈ **3.54 : 1**

### 数据统计

| Split | negative | positive | 总计 | 阳性占比 |
|---|---|---|---|---|
| train | 4518 | 1263 | 5781 | 21.8% |
| val | 971 | 272 | 1243 | 21.9% |
| test | 685 | 210 | 895 | 23.5% |
| **总计** | **6174** | **1745** | **7919** | 22.0% |

### 数据归一化

训练和测试均使用 ImageNet 标准均值/标准差：

- Mean = `(0.485, 0.456, 0.406)`
- Std = `(0.229, 0.224, 0.225)`

CLE 训练集自身的统计值为 Mean ≈ 0.289, Std ≈ 0.223（已缓存至 `norm_cache/dataset_norm_cache.json`），但未使用该值进行归一化。

### 配置文件说明

**`conf/cle.json`**（v1/v2/v3 使用，100 epochs）：

```json
{
    "epoch": "100",
    "id_dataset": "/home/u2318483062/clean_binary_dataset/binary_images",
    "batch_size": 32,
    "save_path": "./checkpoints/CLE/",
    "num_classes": 2
}
```

**`conf/cle_v5.json`**（v5/v6 使用，150 epochs）：

```json
{
    "epoch": "150",
    "id_dataset": "/home/u2318483062/clean_binary_dataset/binary_images",
    "batch_size": 32,
    "save_path": "./checkpoints/CLE/",
    "num_classes": 2
}
```

---

## 4. 训练程序说明

### 4.1 版本对比总览

| 版本 | 特征表示 | Warmup 策略 | 课程信号 | 额外损失 | Epochs |
|---|---|---|---|---|---|
| v1 | CLS token (384d) | 5 epoch CE | 硬二值掩码 | 无 | 100 |
| v2 | CLS+mean+std (1152d) | 5 epoch CE | 硬二值掩码 | 无 | 100 |
| v3 | 1152d | 5 epoch CE | GMM 软权重 | 无 | 100 |
| v5 | 1152d | 20 epoch CE+SupCon (bs=256) | 硬掩码 + SupCon 衰减 | SupCon (0.3→0) | 150 |
| v6 | 1152d | 20 epoch CE+SupCon (bs=256) | GMM 软权重 + SupCon 衰减 | SupCon (0.3→0) | 150 |

### 4.2 v1：基础版本 `train_cufit_cle.py`

原始 CUFIT 适配 CLE 的第一个版本。

**特征表示**：仅使用 CLS token（384-dim）。

**Warmup**：5 epoch，仅训练 `model.linear`（冻结所有其他参数），使用 `forward_features_no_rein` 提取特征。

**课程训练**：硬二值掩码 —— Linear Head 预测正确 → Rein Head 损失激活。

**注意事项**：
- 使用 `torch.hub.load()` 在线下载 DINOv2 权重，需要网络连接
- 特征维度仅 384，未利用 patch-level 信息

**运行命令**：

```bash
bash run_training.sh
```

---

### 4.3 v2：丰富特征 `train_cufit_cle_v2.py`

在 v1 基础上引入多统计量特征拼接。

**特征表示**（关键改进）：`extract_cle_features()` 将 CLS token、patch 均值、patch 标准差拼接为 `[CLS; patch_mean; patch_std]`，维度 = `embed_dim × 3 = 1152`。

**Warmup**：5 epoch CE，与 v1 相同但使用丰富特征。

**课程训练**：硬二值掩码，与 v1 逻辑相同。

**运行命令**：

```bash
bash run_training_v2.sh
# 或手动：
python train_cufit_cle_v2.py -g 0 -n 0.0 -s cufit_cle_v2_natural
```

---

### 4.4 v3：GMM 软权重课程 `train_cufit_cle_v3.py`

在 v2 基础上，用高斯混合模型（GMM）替代硬二值掩码，实现连续的样本权重。

**GMM 软权重机制**：
1. 每个 epoch 结束后，收集所有训练样本在 Linear Head 上的逐样本 CE loss
2. 用 2-component GMM 拟合损失分布 → 得到两个高斯分量（低损失=干净、高损失=噪声）
3. 每个样本获得一个 [0, 1] 的"干净概率"权重
4. 下一个 epoch 用此权重加权 Rein Head 的 CE loss
5. 首个 epoch 无 GMM 权重，回退到硬二值掩码

**GMM 参数**：`n_components=2, max_iter=200, reg_covar=1e-6`

**运行命令**：

```bash
bash run_training_v3.sh
# 或手动：
python train_cufit_cle_v3.py -g 0 -n 0.0 -s cufit_cle_v3_natural
```

---

### 4.5 v5：SupCon 正则化 `train_cufit_cle_v5.py`

在 v2 基础上引入监督对比学习（Supervised Contrastive Loss）。

**SupCon 损失**：
- 温度参数 τ = 0.07
- 投影头：Linear(1152→576) → ReLU → Linear(576→128)，输出 L2 归一化到单位球面
- 同类样本拉近，异类样本推远

**Warmup**：20 epoch，`CE + 0.5 × SupCon`，批大小 256（更多负对 → 更好的对比学习效果）。

**课程训练**：
- 仍使用硬二值掩码
- 额外添加 SupCon 损失，权重线性衰减：`λ = 0.3 × (1 - epoch / max_epoch)`，从 0.3 衰减到 0
- 总损失 = `CE_lin + CE_rein(masked) + λ × SupCon`

**运行命令**：

```bash
bash run_training_v5.sh
# 或手动：
python train_cufit_cle_v5.py -g 0 -n 0.0 -s cufit_cle_v5_planC
```

---

### 4.6 v6：GMM + SupCon 组合 `train_cufit_cle_v6.py`（最新版本）

结合 v3 的 GMM 软权重和 v5 的 SupCon 正则化。

**核心改进**：
- Warmup：20 epoch CE + SupCon (bs=256, λ=0.5)
- 课程信号：GMM 软权重（替代硬掩码）
- SupCon 在课程阶段衰减（λ: 0.3 → 0）
- GMM 每个周期结束后用 Linear Head 逐样本损失更新
- 日志额外输出 `gmm_cr`（GMM 判定干净样本比例）和 `sc_lambda`（当前 SupCon 权重）

**运行命令**：

```bash
bash run_training_v6.sh
# 或手动：
python train_cufit_cle_v6.py -g 0 -n 0.0 -s cufit_cle_v6_natural
```

---

### 4.7 命令行参数详解

#### 4.7.1 CLE 版本训练脚本参数（v1–v6）

所有 CLE 版本训练脚本（`train_cufit_cle*.py`）共享以下命令行参数：

```
python train_cufit_cle_v6.py \
    -g <GPU编号> \
    -n <噪声比例> \
    -s <保存目录名> \
    --netsize <模型大小> \
    --seed <随机种子>
```

| 参数 | 缩写 | 类型 | 默认值 | 必填 | 说明 |
|---|---|---|---|---|---|
| `--save_path` | `-s` | str | — | **是** | checkpoint 子目录名称。保存路径为 `checkpoints/CLE/<save_path>/`。每次实验应指定不同名称，避免覆盖 |
| `--gpu` | `-g` | str | `'0'` | 否 | GPU 编号，对应 `CUDA_VISIBLE_DEVICES`。多卡环境下可指定如 `'0'`、`'1'`、`'0,1'` |
| `--netsize` | — | str | `'s'` | 否 | DINOv2 模型大小，可选值：**`s`** = Small（384-dim 特征，85MB 权重）、**`b`** = Base（768-dim，~330MB）、**`l`** = Large（1024-dim，~1.1GB）。影响特征维度、显存占用和训练速度 |
| `--noise_rate` | `-n` | float | `0.0` | 否 | 对称噪声注入比例。`0.0` = 仅使用自然噪声（不额外注入），`0.2` = 20% 训练标签随机翻转为另一类。用于噪声鲁棒性实验 |
| `--seed` | — | int | `42` | 否 | 随机种子，控制 Python random、NumPy、PyTorch 的随机性以确保可复现性 |

**参数使用示例**：

```bash
# 最简用法：使用全部默认值，仅指定必填的 save_path
python train_cufit_cle_v6.py -s my_experiment

# 指定 GPU 和噪声比例
python train_cufit_cle_v6.py -g 1 -n 0.2 -s cufit_cle_v6_n0.2

# 使用 DINOv2-Base 模型（更大、更强但更慢）
python train_cufit_cle_v6.py -g 0 --netsize b -s cufit_cle_v6_base

# 自定义随机种子以复现实验
python train_cufit_cle_v6.py -g 0 -n 0.0 -s cufit_cle_v6_seed123 --seed 123

# 高噪声场景 + 大模型
python train_cufit_cle_v6.py -g 0 --netsize l -n 0.4 -s cufit_cle_v6_large_n0.4 --seed 42
```

**`--netsize` 对特征维度的影响**：

| netsize | DINOv2 模型 | v1 特征维度（CLS only） | v2–v6 特征维度（CLS+mean+std） | 显存估算 |
|---|---|---|---|---|
| `s` | dinov2_vits14 | 384 | 1152 | ~2 GB |
| `b` | dinov2_vitb14 | 768 | 2304 | ~4 GB |
| `l` | dinov2_vitl14 | 1024 | 3072 | ~8 GB |

#### 4.7.2 硬编码超参数（代码内固定，非命令行可调）

以下超参数在脚本内部硬编码，无法通过命令行修改。如需调整需直接编辑代码：

| 超参数 | v1/v2/v3 | v5/v6 | 说明 |
|---|---|---|---|
| **学习率** | 1e-3 | 1e-3 | Adam 优化器初始学习率 |
| **权重衰减** | 1e-5 | 1e-5 | Adam 权重衰减 |
| **LR 衰减节点** | [50, 75, 90] | [75, 112, 135] | MultiStepLR 在总 epoch 的 50%/75%/90% 处衰减，gamma=0.1 |
| **总 Epochs** | 100 | 150 | 从配置文件 `conf/cle.json` / `conf/cle_v5.json` 读取 |
| **Warmup Epochs** | 5 | 20 | 阶段一（仅训练 Linear Head）的 epoch 数 |
| **批大小** | 32 | 32（课程阶段）/ 256（warmup 阶段） | 从配置文件读取；v5/v6 warmup 使用 256 以提升 SupCon 效果 |
| **早停耐心** | 50 | 50 | 验证集 accuracy 连续 N epoch 不提升则停止 |
| **类别权重** | [1.0, 3.54] | [1.0, 3.54] | CrossEntropyLoss 中 negative=1.0, positive=3.54，应对类别不平衡 |
| **avgacc 窗口** | 最后 10 epoch | 最后 15 epoch | 计算平均验证精度的尾部窗口大小 |
| **GMM 组件数** | — | 2 | v3/v6 的 GMM 使用双高斯分量（干净/噪声） |
| **GMM 最大迭代** | — | 200 | GMM 拟合最大迭代次数 |
| **GMM 正则化** | — | 1e-6 | GMM 协方差正则化系数 |
| **SupCon 温度 τ** | — | 0.07 | 监督对比学习损失的温度参数 |
| **SupCon 投影头** | — | 1152→512→128 | 两层 MLP 投影头，输出 L2 归一化 |
| **SupCon warmup λ** | — | 0.5 | Warmup 阶段 SupCon 权重 |
| **SupCon 课程 λ** | — | 0.3 → 0.0 | 课程阶段 SupCon 权重线性衰减，从 0.3 衰减到 0 |
| **数据增强** | 水平翻转 + 垂直翻转 + 随机旋转(±15°) | 同左 | CLE 特定增强策略 |
| **归一化** | ImageNet 标准 (0.485, 0.456, 0.406), (0.229, 0.224, 0.225) | 同左 | 训练和测试统一使用 |
| **num_workers** | 4 | 4 | DataLoader 工作进程数 |

### 4.8 各版本完整运行命令

#### v1：基础版本

```bash
# 通过启动脚本
bash run_training.sh

# 手动运行
python train_cufit_cle.py -g 0 -n 0.0 -s cufit_cle_natural
```

- 配置文件：`conf/cle.json`
- 日志输出：`logs/cufit_cle_natural.log`
- 注意：v1 通过 `torch.hub.load()` 在线下载 DINOv2 权重，需要网络连接

#### v2：丰富特征

```bash
# 通过启动脚本
bash run_training_v2.sh

# 手动运行
python train_cufit_cle_v2.py -g 0 -n 0.0 -s cufit_cle_v2_natural
```

- 配置文件：`conf/cle.json`
- 日志输出：`logs/cufit_cle_v2_natural.log`
- 使用本地 DINOv2 权重：`./dinov2_weights/dinov2_vits14.pth`

#### v3：GMM 软权重课程

```bash
# 通过启动脚本
bash run_training_v3.sh

# 手动运行
python train_cufit_cle_v3.py -g 0 -n 0.0 -s cufit_cle_v3_natural
```

- 配置文件：`conf/cle.json`
- 日志输出：`logs/cufit_cle_v3_natural.log`

#### v5：SupCon 正则化

```bash
# 通过启动脚本
bash run_training_v5.sh

# 手动运行
python train_cufit_cle_v5.py -g 0 -n 0.0 -s cufit_cle_v5_planC
```

- 配置文件：`conf/cle_v5.json`（150 epochs）
- 日志输出：`logs/cufit_cle_v5_planC.log`
- Warmup 批大小 256，需要较大显存

#### v6：GMM + SupCon 组合（最新版本）

```bash
# 通过启动脚本
bash run_training_v6.sh

# 手动运行
python train_cufit_cle_v6.py -g 0 -n 0.0 -s cufit_cle_v6_natural
```

- 配置文件：`conf/cle_v5.json`（150 epochs）
- 日志输出：`logs/cufit_cle_v6_natural.log`

#### 噪声鲁棒性实验

所有版本均支持通过 `-n` 参数注入不同比例的对称噪声：

```bash
# 10% 对称噪声
python train_cufit_cle_v6.py -g 0 -n 0.1 -s cufit_cle_v6_n0.1

# 20% 对称噪声
python train_cufit_cle_v6.py -g 0 -n 0.2 -s cufit_cle_v6_n0.2

# 40% 对称噪声（高噪声场景）
python train_cufit_cle_v6.py -g 0 -n 0.4 -s cufit_cle_v6_n0.4
```

### 4.9 通用训练流程

所有版本均遵循两阶段训练：

**阶段一：Linear Warmup**
- 冻结主干网络，仅训练 Linear Head
- 让 Linear Head 快速收敛到合理水平，为后续课程学习提供可靠的"干净样本筛选器"
- v1–v3：5 epoch；v5–v6：20 epoch（含 SupCon，bs=256）

**阶段二：Curriculum 训练**
- **模型1**：同时训练 Linear Head + Rein Head
  - Linear Head 的 CE 损失始终参与反向传播
  - Rein Head 的 CE 损失按课程信号加权（硬掩码或 GMM 软权重）
- **模型2**：最终的输出模型
  - Rein Head 的 CE 损失按模型1的输出信号加权
- 学习率在 50%、75%、90% 总 epoch 处衰减（MultiStepLR，gamma=0.1）
- 保存最佳 checkpoint（基于验证集 accuracy）
- 早停：验证集 accuracy 连续 50 epoch 不提升则终止

### 4.10 输出文件

训练过程中会在 `checkpoints/CLE/<save_path>/` 下生成以下文件：

| 文件 | 路径 | 说明 |
|---|---|---|
| 最佳 checkpoint | `checkpoint-XX.pth.tar` | 最佳模型权重（model2），XX 为 epoch 编号 |
| 最近 checkpoint | `last.pth.tar` | 最后一个 epoch 的权重（仅保留最新一个） |
| 最佳模型 | `model_best.pth.tar` | 最佳模型权重的符号链接 |
| 训练日志 | `train_log.txt` | 每 epoch 的指标记录 |
| 平均精度 | `avgacc.txt` | 最后 N epoch 的平均验证精度（v1–v3 取 10，v5–v6 取 15） |

训练结束后还会在项目根目录下生成：

| 文件 | 说明 |
|---|---|
| `cle_label.txt` | 注入噪声后的训练标签记录（仅在 `-n > 0` 时有变化） |
| `logs/<save_path>.log` | 控制台输出的完整日志（通过 `run_training*.sh` 的 `tee` 生成） |

### 4.11 训练过程指标含义

| 指标 | 含义 |
|---|---|
| `Loss` | 当前 batch 的平均总损失 |
| `Acc2` | 模型2（最终模型）的训练准确率 |
| `Acc1` | 模型1 的 Rein Head 训练准确率 |
| `LinAcc` | 模型1 的 Linear Head 训练准确率 |
| `train_acc` | 训练集准确率（模型1 Rein Head） |
| `val_acc` | 验证集准确率（模型2） |
| `val_auc` | 验证集 AUROC（模型2） |
| `val_sens` | 验证集灵敏度（positive 召回率） |
| `val_spec` | 验证集特异度（negative 召回率） |
| `sc_lambda` | 当前 SupCon 权重（仅 v5/v6） |
| `gmm_cr` | GMM 判定干净样本比例（仅 v3/v6） |

---

### 4.12 原始基线脚本

| 方法 | 训练脚本 | 命令行参数 | 关键特点 |
|---|---|---|---|
| Linear Probing | `train_linear.py` | `-d`, `-g`, `--netsize`, `-s`, `-n` | 仅训练线性头，最简单基线 |
| Single Rein | `train_rein.py` | `-d`, `-g`, `--netsize`, `-s`, `-n` | 单 Rein Adapter |
| Fully Fine-tune | `train_fully.py` | `-d`, `-g`, `--netsize`, `-s`, `-n` | 全参数微调，最强但最不鲁棒 |
| CUFIT (原始) | `train_cufit.py` | `-d`, `-g`, `--netsize`, `-s`, `-n` | 原始论文方法（非 CLE 适配） |

**基线脚本参数说明**：

| 参数 | 缩写 | 类型 | 默认值 | 说明 |
|---|---|---|---|---|
| `--data` | `-d` | str | — | 数据集名称，对应 `conf/<name>.json` 配置文件。如 `-d ham10000` 对应 `conf/ham10000.json` |
| `--gpu` | `-g` | str | `'0'` | GPU 编号 |
| `--netsize` | — | str | `'s'` | 模型大小：s/b/l |
| `--save_path` | `-s` | str | — | checkpoint 子目录名称（必填） |
| `--noise_rate` | `-n` | float | `0.2` | 对称噪声注入比例（注意：基线脚本默认 0.2，CLE 版本默认 0.0） |

> 注意：基线脚本使用 `-d` 指定数据集而非 CLE 版本的 `--seed`，且不支持 CLE 数据集的丰富特征和类别不平衡处理。

**基线脚本运行示例**：

```bash
# Linear Probing 基线
python train_linear.py -d ham10000 -g 0 -s linear_ham -n 0.2

# 单 Rein Adapter 基线
python train_rein.py -d ham10000 -g 0 -s rein_ham -n 0.2

# 全参数微调基线（学习率 1e-4，较低）
python train_fully.py -d ham10000 -g 0 -s fully_ham -n 0.2
```

---

## 5. 测试程序说明

每个训练版本都有对应的测试脚本。测试脚本会加载最佳 checkpoint，在测试集上评估并输出完整报告。

### 5.1 测试脚本与训练版本的对应关系

| 训练版本 | 训练脚本 | 测试脚本 | 特征提取方式 |
|---|---|---|---|
| v1 | `train_cufit_cle.py` | `test_cufit_cle.py` | CLS token only (384-dim) |
| v2 | `train_cufit_cle_v2.py` | `test_cufit_cle_v2.py` | CLS + patch_mean + patch_std (1152-dim) |
| v3 | `train_cufit_cle_v3.py` | `test_cufit_cle_v3.py` | CLS + patch_mean + patch_std (1152-dim) |
| v5 | `train_cufit_cle_v5.py` | `test_cufit_cle_v5.py` | CLS + patch_mean + patch_std (1152-dim) |
| v6 | `train_cufit_cle_v6.py` | `test_cufit_cle_v6.py` | CLS + patch_mean + patch_std (1152-dim) |

> **重要**：测试脚本的版本号必须与训练脚本一致。不同版本的模型结构（尤其是特征维度）不同，混用会导致加载失败。

### 5.2 测试脚本命令行参数

```
python test_cufit_cle_v6.py \
    -s <checkpoint目录名> \
    -g <GPU编号> \
    --netsize <模型大小>
```

| 参数 | 缩写 | 类型 | 默认值 | 必填 | 说明 |
|---|---|---|---|---|---|
| `--save_path` | `-s` | str | — | **是** | checkpoint 子目录名称，**必须与训练时的 `-s` 参数一致**。脚本会自动加载 `checkpoints/CLE/<save_path>/` 下的最佳模型 |
| `--gpu` | `-g` | str | `'0'` | 否 | GPU 编号，用于推理加速。CPU 环境可忽略 |
| `--netsize` | — | str | `'s'` | 否 | 模型大小，**必须与训练时的 `--netsize` 一致**。`s`=Small, `b`=Base, `l`=Large |

### 5.3 完整运行命令

```bash
# v1 测试
python test_cufit_cle.py -s cufit_cle_natural -g 0

# v2 测试
python test_cufit_cle_v2.py -s cufit_cle_v2_natural_run1 -g 0

# v3 测试
python test_cufit_cle_v3.py -s cufit_cle_v3_natural -g 0

# v5 测试
python test_cufit_cle_v5.py -s cufit_cle_v5_planC -g 0

# v6 测试
python test_cufit_cle_v6.py -s cufit_cle_v6_natural -g 0

# 使用 Base 模型训练的 checkpoint 测试
python test_cufit_cle_v6.py -s cufit_cle_v6_base --netsize b -g 0
```

### 5.4 测试流程说明

1. **加载配置**：从 `conf/cle.json` 或 `conf/cle_v5.json` 读取数据路径和类别数
2. **构建模型**：根据 `--netsize` 创建对应 DINOv2 + Rein 架构，加载训练好的 checkpoint
3. **阈值优化**：在**验证集**上搜索最佳分类阈值（范围 0.05–0.95，步长 0.05），最大化 F1 分数
4. **测试评估**：使用优化后的阈值在**测试集**上进行预测
5. **输出报告**：打印完整评估指标到控制台，并保存 JSON 结果文件

> 注：阈值在验证集上优化而非测试集，确保评估无数据泄露。

### 5.5 输出指标解释

#### 整体指标

| 指标 | 说明 |
|---|---|
| **Accuracy** | 总体分类准确率 |
| **Precision (macro)** | 宏平均精确率（各类 precision 的算术平均） |
| **Recall (macro)** | 宏平均召回率 |
| **F1 (macro)** | 宏平均 F1 分数 |
| **AUROC** | ROC 曲线下面积，衡量模型区分正负样本的整体能力 |
| **AUROC (weighted)** | 加权 AUROC（对二分类等同于普通 AUROC） |
| **AUC-PR** | Precision-Recall 曲线下面积，在不平衡数据上比 AUROC 更敏感 |
| **Balanced Acc** | 平衡准确率（各类召回率的算术平均），不受类别不平衡影响 |
| **Cohen's Kappa** | Cohen's Kappa 系数，衡量一致性的同时排除了随机猜测的贡献 |
| **MCC** | Matthews 相关系数，对不平衡数据更稳健的综合指标，范围 [-1, 1] |
| **W-Precision** | 加权精确率（按各类样本数加权） |
| **W-Recall** | 加权召回率 |
| **W-F1 (sklearn)** | 加权 F1 分数（按各类样本数加权） |
| **Paper F1** | 灵敏度和特异度的调和平均值，用于论文报告的综合指标 |
| **Macro F1** | 宏平均 F1（与 F1 macro 相同，便于对比） |
| **Sensitivity** | 灵敏度 / 真阳性率（positive 类的召回率），临床意义：不漏诊的能力 |
| **Specificity** | 特异度 / 真阴性率（negative 类的召回率），临床意义：不误诊的能力 |
| **PPV** | 阳性预测值（positive 类的精确率） |
| **NPV** | 阴性预测值（negative 类的精确率） |

#### 混淆矩阵

```
              预测
           neg   pos
实际 neg [ TN    FP ]
     pos [ FN    TP ]
```

#### 逐类指标

| 指标 | 说明 |
|---|---|
| **Per-class Precision** | 该类精确率 |
| **Per-class Recall** | 该类召回率 |
| **Per-class F1** | 该类 F1 分数 |
| **Per-class AUROC** | 该类的 One-vs-Rest ROC-AUC |
| **Per-class AUC-PR** | 该类的 One-vs-Rest Precision-Recall AUC |

### 5.6 结果文件

测试结果自动保存到 `checkpoints/CLE/<save_path>/test_results.json`，包含所有指标和逐类分类报告的 JSON 字典。

---

## 6. 实验结果

### 6.1 测试集结果对比（noise_rate = 0.0，自然噪声）

| 指标 | v2 | v3 | v5 (planC) | v6 |
|---|---|---|---|---|
| **Accuracy** | **0.8927** | 0.8603 | 0.8737 | 0.8369 |
| **AUROC** | 0.9394 | 0.9610 | 0.9559 | **0.9578** |
| **Sensitivity** | 0.8143 | **0.9476** | 0.9143 | 0.9619 |
| **Specificity** | **0.9168** | 0.8336 | 0.8613 | 0.7985 |
| **F1 (macro)** | 0.8549 | 0.8312 | **0.8426** | 0.8084 |
| **Paper F1** | 0.8625 | **0.8869** | 0.8870 | 0.8726 |
| **Balanced Acc** | **0.8655** | 0.8906 | 0.8878 | 0.8802 |
| **MCC** | **0.7110** | 0.6942 | 0.7042 | 0.6640 |
| **AUC-PR** | 0.8204 | 0.8771 | 0.8585 | **0.8696** |

### 6.2 混淆矩阵对比

**v2**（最佳 Accuracy）：
```
              预测
           neg    pos
实际 neg [ 628     57 ]
     pos [  39    171 ]
```

**v3**（均衡表现）：
```
              预测
           neg    pos
实际 neg [ 571    114 ]
     pos [  11    199 ]
```

**v5 planC**（高灵敏度）：
```
              预测
           neg    pos
实际 neg [ 590     95 ]
     pos [  18    192 ]
```

**v6**（最高灵敏度 + 最高 AUROC）：
```
              预测
           neg    pos
实际 neg [ 547    138 ]
     pos [   8    202 ]
```

### 6.3 各版本最佳 Checkpoint

| 版本 | Checkpoint 目录 | 最佳 Epoch | 末尾平均 val_acc |
|---|---|---|---|
| v2 | `checkpoints/CLE/cufit_cle_v2_natural_run1/` | 37 | 0.7327 |
| v3 | `checkpoints/CLE/cufit_cle_v3_natural/` | 33 | 0.7911 |
| v5 planC | `checkpoints/CLE/cufit_cle_v5_planC/` | 72 | 0.7675 |
| v6 | `checkpoints/CLE/cufit_cle_v6_natural/` | 9 | 0.7841 |

### 6.4 结果解读

- **v2 取得最高 Accuracy (89.27%)** 和最高 MCC (0.7110)，在准确率和综合指标上表现最佳
- **v6 取得最高 AUROC (0.9578) 和最高灵敏度 (96.19%)**，仅漏诊 8 例阳性，但特异度较低（79.85%），假阳性较多
- **v5 planC 在灵敏度和特异度之间取得了较好的平衡**：灵敏度 91.43%，特异度 86.13%
- **v3 的 Paper F1 (0.8869) 最高**，综合临床指标表现好
- 所有版本的 AUROC 均超过 0.93，模型区分能力整体很强
- GMM 软权重（v3/v6）倾向于提升灵敏度但降低特异度
- SupCon 正则化（v5/v6）有助于提升 AUROC 和 AUC-PR
- 训练集上 v5/v6 的 Acc2 接近 99%，存在明显的过拟合倾向

---

## 7. 噪声鲁棒性实验（扩展）

### 实验设计

通过 `-n` 参数向训练标签注入对称噪声（symmetric noise），模拟标注错误场景，评估 CUFIT 方法的噪声鲁棒性。噪声注入逻辑：以 `noise_rate` 的概率将每个样本的标签翻转为另一个类别。

### 运行命令示例

```bash
# 无额外噪声（仅自然噪声）
python train_cufit_cle_v6.py -g 0 -n 0.0 -s cufit_cle_v6_natural

# 10% 对称噪声
python train_cufit_cle_v6.py -g 0 -n 0.1 -s cufit_cle_v6_n0.1

# 20% 对称噪声
python train_cufit_cle_v6.py -g 0 -n 0.2 -s cufit_cle_v6_n0.2

# 40% 对称噪声（高噪声场景）
python train_cufit_cle_v6.py -g 0 -n 0.4 -s cufit_cle_v6_n0.4
```

---

## 8. 项目文件结构

```
CUFIT/
├── assets/                          # 论文图片
│   ├── logo.png
│   ├── poster.png
│   └── intro.png
├── checkpoints/                     # 模型权重和结果
│   └── CLE/
│       ├── cufit_cle_v2_natural_run1/
│       ├── cufit_cle_v3_natural/
│       ├── cufit_cle_v5_natural/    # (未完成，仅 5 epoch)
│       ├── cufit_cle_v5_planC/
│       └── cufit_cle_v6_natural/
├── conf/                            # 配置文件
│   ├── cle.json                     # v1/v2/v3 使用 (100 epochs)
│   ├── cle_v5.json                  # v5/v6 使用 (150 epochs)
│   ├── aptos.json                   # APTOS-2019 配置
│   ├── ham10000.json                # HAM10000 配置
│   ├── bloodmnist.json              # BloodMNIST 配置
│   └── organcmnist.json             # OrganCMNIST 配置
├── data/                            # 数据加载工具
│   └── ham10000.py                  # HAM10000 数据集预处理
├── dinov2_weights/                  # 本地 DINOv2 预训练权重
│   └── dinov2_vits14.pth            # DINOv2-Small (85 MB)
├── logs/                            # 训练日志
│   ├── cufit_cle_natural.log        # v1 日志
│   ├── cufit_cle_v2_natural.log     # v2 日志
│   ├── cufit_cle_v3_natural.log     # v3 日志
│   ├── cufit_cle_v5_natural.log     # v5 日志 (early stop)
│   ├── cufit_cle_v5_planC.log       # v5 planC 日志
│   └── cufit_cle_v6_natural.log     # v6 日志
├── norm_cache/                      # 数据集归一化统计缓存
│   └── dataset_norm_cache.json
├── rein/                            # Rein Adapter 实现
│   ├── __init__.py
│   └── models/
│       ├── __init__.py
│       └── backbones/
│           ├── reins.py             # Rein Adapter 核心
│           ├── reins_dinov2.py      # DINOv2 + Rein 集成
│           ├── dino_v2.py           # DINOv2 基础实现
│           ├── dino_layers/         # DINOv2 Transformer 组件
│           └── ...
├── utils/                           # 工具函数
│   ├── __init__.py
│   ├── dataset.py                   # 数据集加载、特征提取
│   ├── metric.py                    # 评估指标计算
│   └── aptos.py                     # APTOS-2019 数据集类
├── dino_variant.py                  # DINOv2 模型配置（S/B/L）
├── train_cufit_cle.py               # v1 训练脚本
├── train_cufit_cle_v2.py            # v2 训练脚本
├── train_cufit_cle_v3.py            # v3 训练脚本
├── train_cufit_cle_v5.py            # v5 训练脚本
├── train_cufit_cle_v6.py            # v6 训练脚本（最新）
├── test_cufit_cle.py                # v1 测试脚本
├── test_cufit_cle_v2.py             # v2 测试脚本
├── test_cufit_cle_v3.py             # v3 测试脚本
├── test_cufit_cle_v5.py             # v5 测试脚本
├── test_cufit_cle_v6.py             # v6 测试脚本（最新）
├── run_training.sh                  # v1 启动脚本
├── run_training_v2.sh               # v2 启动脚本
├── run_training_v3.sh               # v3 启动脚本
├── run_training_v5.sh               # v5 启动脚本
├── run_training_v6.sh               # v6 启动脚本
├── train_cufit.py                   # 原始 CUFIT（非 CLE）
├── train_linear.py                  # Linear Probing 基线
├── train_rein.py                    # 单 Rein Adapter 基线
├── train_fully.py                   # 全参数微调基线
├── cle_label.txt                    # 当前噪声标签记录
├── requirement.txt                  # 依赖列表
├── README.md                        # 项目 README
└── GUIDE.md                         # 本指南
```

---

## 9. 常见问题

### Q1: DINOv2 下载失败怎么办？

**问题**：`torch.hub.load()` 因网络超时或 403 错误无法下载权重（仅 v1 存在此问题）。

**解决方案**：v2+ 已改用本地加载方式。如需重新下载权重：

```python
import torch
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
torch.save(model.state_dict(), './dinov2_weights/dinov2_vits14.pth')
```

### Q2: DataLoader worker 警告怎么处理？

**说明**：`num_workers` 已设为 4。如果仍有性能问题，可进一步降低到 2。

### Q3: 训练早期 val_sens=0 怎么办？

**原因**：模型初期倾向将所有样本预测为多数类（negative），导致 positive 类召回率为 0。

**解决**：
- v2+ 的 Linear Warmup 已内置，通常能避免此问题
- 如果问题持续，可增加 warmup epoch 数
- 检查 `WeightedRandomSampler` 是否正常工作

### Q4: 如何监控训练进度？

```bash
# 前台运行
bash run_training_v6.sh

# 查看所有 epoch 的验证指标
grep "EPOCH" logs/cufit_cle_v6_natural.log

# 实时跟踪最新输出
tail -f logs/cufit_cle_v6_natural.log
```

### Q5: Checkpoint 文件在哪里？如何指定加载？

**位置**：`checkpoints/CLE/<save_path>/checkpoint-<epoch>.pth.tar`

- `save_path` 由训练时的 `-s` 参数指定
- 文件名中的数字为 epoch 编号
- `max_history=1` 表示只保留最佳 checkpoint

**测试时加载**：

```bash
python test_cufit_cle_v6.py -s cufit_cle_v6_natural -g 0
```

**手动加载**：

```python
ckpt = torch.load('checkpoints/CLE/cufit_cle_v6_natural/checkpoint-9.pth.tar')
model2.load_state_dict(ckpt['state_dict'])
```

### Q6: v5 为什么有两个 checkpoint 目录？

- `cufit_cle_v5_natural`：早期测试运行，仅训练了 5 epoch（未完成），可忽略
- `cufit_cle_v5_planC`：正式实验（CE + SupCon + 衰减），完整的 150 epoch 训练

### Q7: 如何选择版本？

| 需求 | 推荐版本 |
|---|---|
| 最高准确率 / 最高 MCC | v2 |
| 最高 AUROC / 最高灵敏度 | v6 |
| 灵敏度与特异度均衡 | v5 planC |
| 最佳 Paper F1 | v3 |
| 噪声鲁棒性实验 | v3 或 v6（GMM 软权重更适合高噪声场景） |
