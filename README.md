# KLRS

这是一个围绕 **KLRS（Kullback-Leibler Risk Sensitive）** 思路组织的研究型代码仓库，当前包含三个相对独立的实验模块：

1. **LongTailed**：面向长尾图像分类（主要是 CIFAR-10/100）的训练代码，支持 CE / Focal / LDAM / KLRS / CVaR-DRO 等损失。
2. **LabelDistributionShift**：面向标签分布漂移（以 HIV、Adult 数据为例）的二分类实验与若干鲁棒优化基线。
3. **NewsVendor**：基于锥优化（`coptpy`）实现的 Newsvendor 相关鲁棒决策模型（ERM、KLRS、TERM、KLDRO）。

> ⚠️ 该仓库更接近论文/实验代码而非工程化产品：路径、依赖和运行方式存在一定“实验脚本风格”。建议先阅读本文的“已知注意事项”。

---

## 目录结构

```text
KLRS/
├── LongTailed/
│   ├── train.py                 # 长尾分类主训练脚本
│   ├── mylosses.py              # CE/Focal/LDAM/KLRS/CVaRDRO 等损失
│   ├── myDatasets.py            # 不平衡 CIFAR-10/100 构造
│   ├── myDataLoader.py          # 数据加载
│   ├── myutils.py               # 日志、评估、checkpoint 等工具
│   ├── joint_dro.py             # DRO 相关计算
│   └── preprocess.py            # 预处理辅助
├── LabelDistributionShift/
│   ├── variance_reduction3.py   # 主实验脚本（多目标可选）
│   ├── create_datasets.py       # HIV/Adult 数据加载与转换
│   ├── simple_projections.py    # χ² 球上的概率投影算法
│   └── data/                    # Adult/HIV 原始数据
└── NewsVendor/
    └── solversolving.py         # Newsvendor 的 ERM/KLRS/TERM/KLDRO 建模
```

---

## 环境与依赖

仓库中没有统一锁定版本，但建议先创建虚拟环境并安装基础依赖。

### 推荐方式（requirements）

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

### 手动安装（不含 `coptpy`）

```bash
python -m pip install numpy pandas scipy scikit-learn tqdm torch torchvision
```

`coptpy` 依赖 COPT 求解器授权与本地安装，请参考 COPT 官方安装说明。

---

## 常见问题：`ModuleNotFoundError: No module named 'numpy'`

如果你遇到这个报错，通常是因为：

- 当前 Python 解释器与安装 `numpy` 的解释器不是同一个；
- 没有激活虚拟环境；
- 依赖未安装成功。

按下面步骤排查：

1. 查看当前解释器路径：

```bash
which python
python -V
python -m pip -V
```

2. 重新安装 `numpy` 到“当前解释器”：

```bash
python -m pip install -U pip
python -m pip install numpy
```

3. 验证安装成功：

```bash
python -c "import numpy as np; print(np.__version__)"
```

4. 再运行你的脚本：

```bash
python LabelDistributionShift/simple_projections.py
```

> 建议始终使用 `python -m pip ...`，避免 `pip` 指向了另一个 Python 环境。

---

## 我看不到 README 更新怎么办？

请确认你本地是否已拉到最新提交：

```bash
git branch --show-current
git log --oneline -n 3
git pull
```

如果你在 GitHub 上看不到更新，通常是因为改动在 **PR 分支** 还未合并到默认分支（例如 `main`）。

---

## 模块说明与快速开始

## 1) LongTailed（长尾图像分类）

### 功能概览

`LongTailed/train.py` 提供了大量可配置参数，核心包括：

- 数据：`--dataset`（如 `cifar10`, `cifar100`）、`--imb_type`、`--imb_factor`
- 模型：`--model`（默认 `resnet18`）
- 损失：`--loss_type`（`ce`, `focal`, `ldam`, `klrs`, `cvardro` 等）
- 训练：`--epochs`, `--lr`, `--gpus`, `--seed`
- KLRS 相关：`--target`, `--epsilon`, `--bisec_freq` 等

### 示例命令

> 在 `LongTailed/` 目录下执行：

```bash
python train.py \
  --dataset cifar10 \
  --model resnet18 \
  --loss_type klrs \
  --imb_type exp \
  --imb_factor 0.01 \
  --epochs 200 \
  --gpus 0 \
  --seed 0
```

---

## 2) LabelDistributionShift（标签分布漂移）

### 功能概览

`LabelDistributionShift/variance_reduction3.py` 支持多个目标函数/方法：

- `erm`（经验风险最小化）
- `dro`（distributionally robust optimization）
- `klrs`
- `fl`（focal loss）
- `tilting`（TERM 风格）
- `hrm`
- `learnreweight`

并通过 `create_datasets.py` 加载并处理 HIV/Adult 数据。

### 示例命令

> 在 `LabelDistributionShift/` 目录下执行（示例：KLRS）：

```bash
python variance_reduction3.py \
  --obj klrs \
  --target 0.15 \
  --num_iters 10000 \
  --lr 0.1
```

---

## 3) NewsVendor（鲁棒订货决策）

`NewsVendor/solversolving.py` 中定义了多个类：`ERM`、`KLRS`、`TERM`、`KLDRO`。

用于构建并求解不同风险偏好下的 Newsvendor 优化模型。此模块依赖 `coptpy` 的指数锥建模能力。

---

## 已知注意事项

1. **存在硬编码路径**
   - `LongTailed/train.py` 中部分 KLRS 续训/读取逻辑使用了作者本地绝对路径（`/home/...`）。
2. **部分模块耦合外部环境**
   - NewsVendor 需要本地可用的 COPT 许可证。
3. **数据文件命名/组织可能需要手动对齐**
   - Adult 数据加载函数里用到 `adult.train` / `adult.test`，实际数据文件请确保命名一致。

