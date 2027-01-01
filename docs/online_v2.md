# MRAD-CLIP 第三个创新点 V2 · 利用目标域历史纠正局部误报

## 研究目标与适用范围

已知同一产品类别的一段无标签图像流。源域的 CLIP 文本分支可能把目标域稳定出现的局部结构判断为缺陷。V2 尝试从此前出现的相似局部结构中估计正常响应范围，仅在证据充分时压低超出该范围的分数。整个过程中不训练模型，不修改源域记忆或提示，不读取未来样本，不假定正常图像占多数。

这是**有已知类别边界的因果在线测试时适应**。它需要同类别历史，与单图零样本推理的可用信息不同。标签和掩码仅用于更新结束后的评估。若没有同类历史则保留基线。每类独立重置，窗口内相同图像的重复输入回退到基线且不计新票。窗口淘汰后的重复图仍可能再次出现。

## 复现与入口

仓库根目录、已有 mrad 环境。在当前 WSL 上可用以下命令。完整参数均可在命令行覆盖。先选择新的输出目录，配对评测会拒绝覆盖已有 CSV。

```bash
cd /home/chen/research/projects/MRAD
conda activate mrad
COMMON=(--model_type mrad-clip --dataset mvtec
  --data_path /home/chen/research/datasets/processed/ZSAD/mvtec_anomaly_detection
  --checkpoint_path ./checkpoints/test_on_mvtec.pth --cache_dir ./cache
  --clip_cache "$HOME/.cache/clip" --device cuda:0 --seed 0
  --online --online_config configs/online_v2.json)

# V2 单独评估 15 类，默认四项指标
python test.py "${COMMON[@]}" --save_path ./results/mvtec/V2_seed0

# 相同图像、相同顺序、一次编码，七个对照。去掉 --no_pixel_aupro 可评估 AUPRO
python test.py "${COMMON[@]}" --category zipper --online_ablation --no_pixel_aupro \
  --save_path ./results/mvtec/paired_zipper_seed0

# 全类别多顺序对照，包含 AUPRO，时间开销较大
for seed in 0 1 2; do
  python test.py "${COMMON[@]}" --seed "$seed" --online_ablation \
    --save_path "./results/mvtec/paired_seed${seed}"
done

python -m unittest discover -s tests -v
```

- 不传 `--online` 且不传在线配置时使用原始 MRAD。只传 `--online` 仍为 V1。现有 A–E 入口和 JSON 保持兼容，见 [V1 说明](online_memory.md)。
- 随机顺序按类别依次消耗同一个随机数生成器。单独选择某类与全量运行的同类顺序可能不同，即使 seed 相同。请在同一配对结果内比较，不混用旧日志。原元数据可能按缺陷类型排序，`--online_keep_order` 仅适合作为额外顺序压力测试。
- 另测 VisA 时换用对应数据目录、`--dataset visa` 和 `--checkpoint_path ./checkpoints/test_on_visa.pth`，项目自动切换为 MVTec 源库。
- 修改 `configs/online_v2.json` 的副本可消融 `radius=0/1/2`、`conflict=false`、`max_weight=0`。空间半径改变检索与校准历史，需独立运行。固定模型、类别范围、样本顺序和其余参数。
- `--metrics image-level` 仅计算图像指标。`--no_pixel_aupro` 仅跳过计算开销较大的 AUPRO。配对模式按类别释放热图，仍需为当前类的七组热图留出足够 CPU 内存。

## 数学定义

设当前 Patch 的原始异常分数为 p，源域区域缓存异常分数为 s。模型及源域部分完全冻结。取 CLIP 文本分支使用的 1×1、3×3、5×5 平均池化后归一化的最后一层投影特征 f，另取 5×5 去掉中心 3×3 后的环形上下文 c，均做 L2 归一化。

### 1. 候选与局部匹配

保留最近 32 张不同图的 (f,c,p,L,d_cal)，其中 L = [max(p,s) < 0.5] 为候选正常标志。所有样本可参与重复模式判断，只有 L 为真的历史位置能提供普通正常参考。预测后的降分不会改变 L。

对每个当前位置和每一张历史图，在半径 1 的有效邻域内保留上下文余弦 ≥ 0.85 的位置，选取中心余弦 + 0.25 × 上下文余弦最高的位置。中心位置有 1e-6 的平局优先项。没有候选时弃票，单张历史图最多一票。记上下文有效集合为 A，其中 L 为真的集合为 R，中心距离 d = max(0,1−cos)。

### 2. 仅由历史估计正常距离范围

当前 L 为真时，计算 R 中 d 的中位数作为本次 d_cal；否则记缺失。本次观测在提交后才可用于未来校准。某位置历史有效 d_cal 至少有 4 次时使用该位置的中位数 μ 与 MAD，否则用当前类别窗口内所有有效观测的中位数与 MAD。至少 4 张历史图拥有有效校准观测才启用修正。

```text
σ = max(1.4826 × MAD, 0.01)
z = (d − μ) / σ
M = {j ∈ A | d ≤ 0.15 且 z ≤ 2}
N = M ∩ R
```

MAD 为绝对中位差。距离仅决定证据强度，不直接转换为异常概率。实现采用 PyTorch nanmedian，偶数个样本取较低中位数。没有足够历史或校准缺失时，本帧分数不变。

### 3. 两条证据路径

- **普通参考**要求 |N| ≥ 4，且 |N| / |R| ≥ 0.6。用 N 中历史原始 CLIP 分数的上界 b = min(0.5, median(p_j) + 1.4826 × MAD(p_j)) 表示正常波动范围。仅修正超出部分。
- **重复冲突**适用于普通参考不足且当前 L 为假。要求 |R| < 4、|M| ≥ 12、|M| / |A| ≥ 0.85，历史前半段与后半段各至少有 4 票。使用 b = 0.5，可靠性另乘 0.5。若历史已有足够正常参考但匹配不一致，则不能用重复模式推翻它。此路径不会将持续报警的 Patch 自动写成普通正常参考。
- 两条路径均受保护。若 p 与 s 同时 ≥ 0.9，拒绝下降。全类没有正常距离校准时，重复出现也不足以触发修正。V2 的 blocked 表示双高报警或已有普通参考明显矛盾，其他证据不足的情况也会回退。
- 重复冲突是一种保守假设。重复缺陷仍可能造成假阴性，异常图很多时尤其需要监测。若所有图都出现完全相同的缺陷，没有外部语义证据时无法仅靠频率判断正常性。

### 4. 有界修正与输出

普通路径的有效投票集合 U=N、一致性 a=|N|/|R|。重复路径 U=M、a=0.5×|M|/|A|。无路径时 w=0。

```text
n = |U|
q = 1 − 0.5 × clip(median(z_j, j ∈ U), 0, 2)
w = 0.35 × n/(n+6) × a × q × clip(p/0.5, 0, 1)
Δ = min(0.10, w × max(0, p−b))
p' = p − Δ
```

正常分数同步增加 Δ，保持二分类总和。历史越多仅提高支持项的上限，一致性差时权重仍可降低。修正后使用原有双线性插值、高斯平滑、最高 1% 像素均值，以及默认 0.7 的源域图像缓存权重。对同一输入，V2 不会提高 Patch 异常分数。这个性质不能保证排序、召回或 AUPRO 单调变好。

## 伪代码

```text
冻结 MRAD-CLIP 及两个源域缓存
对每个已知产品类别
    清空目标历史 H
    对图像流中的每张 x
        f, p, s, g ← MRAD-CLIP(x)
        L ← max(p, s) < 0.5
        p_new ← p
        若 x 未在窗口内重复
            A, R, d ← 在 H 的每张图中做带上下文的局部匹配
            d_cal ← 仅对当前 L 为真的位置计算 median(d[R])
            μ, σ ← 从 H 的历史 d_cal 估计，排除当前图
            若校准充分
                M, N ← 距离门限匹配、其中的正常参考
                对每个 Patch
                    若两个分支都高度报警，跳过
                    若普通参考可靠，估计正常分数上界 b
                    否则若重复冲突可靠，采用 b=0.5 和半权
                    否则跳过
                    按有效支持、一致性、距离和当前报警强度计算 w
                    p_new ← p − min(0.10, w × max(0,p−b))
        输出由 p_new 和 g 计算的热图与图像分数
        若非重复，将 f、上下文、原始 p、L、d_cal 加入 H，淘汰最旧记录
        只在评估阶段使用标签和掩码
```

## 配对消融与诊断

`--online_ablation` 共享每张图的模型编码。V1 使用原始投影特征和原始默认配置，V2 使用多尺度特征和独立历史。每套历史每张图只提交一次，各组均在上采样和 Top 1% 聚合前拆分。各组对比的含义如下。

| 组别 | 内容 |
|---|---|
| F0_base | 原始预测，不融合 |
| F1_up | 只保留 V1 正向加分 |
| F2_down | 只保留 V1 负向降分 |
| F3_legacy | V1 完整预测 |
| F4_no_blocked_up | V1 去掉 blocked 位置的加分 |
| V2_normal | V2 仅普通参考 |
| V2 | V2 完整预测 |

`paired_metrics.csv` 提供各类和宏平均指标，单位为百分数。`paired_scores.csv` 每张图一行，index 是当前筛选后数据列表的索引。bg 和 defect 以掩码自适应最大池化到 Patch 网格划分，任何覆盖缺陷的区域标记为 defect。用对应的降分总和除以区域计数可计算每个 Patch 的平均降分。candidates 是当帧满足 L 的位置数，不能直接当作实际使用的错误参考数。recurring 是满足条件的位置数，未必产生非零降分。主日志在配对模式下记录 V2。

建议预先固定候选超参数，在源域留出类别上决定参数；已被用于修改设计的 MVTec 类别应披露为开发观察，另用未参与调整的数据和多次随机顺序检验泛化。报告各指标的均值与顺序波动、时间与显存成本。没有证据表明这套默认值最优。
