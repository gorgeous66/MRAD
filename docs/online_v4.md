# MRAD-CLIP 创新点 3 V4　基于风险分层和空间对照的在线局部响应校正

英文工作名为 Risk-Stratified Local Contrast Calibration。本文档描述待验证的算法假设，未主张首次提出、显著提升或通用最优。配置入口为 `configs/online_v4.json`，不改变原 F0、V1、V2、V3 的默认行为。

## 一、动机与预先约定

V3 中本图提示相对同品类互换提示在四个目标域改善了像素 AUROC，但交叉打分相对 no_cross 仅在 MPDD 上稳定改善像素 AUROC。MPDD 的图像级 AUROC 相对 F0 五轮均下降。V4 保留 MRAD 生成的本图文本，把历史信息的作用限定为解释可重复的正向局部响应。目标是减少正常重复结构上的误报，同时尽量保留当前图独有的异常。V4 只校正分割，不承诺图像级提升。

假设同一产品流中的结构可粗略对齐，而且某一位置的重复伪响应可以同时出现在相对低风险和高风险历史图中。无需提供目标域正常图、类别阈值、缺陷比例、目标标签或未来帧。仍需已知产品流边界，主实验按类别切流并清空记忆。同类别跨视角大位移、持续同位置同形状的真实缺陷、流中快速分布漂移、源风险完全失效时，假设可能不成立。不能由“无需正常图多数”推导出抗任意污染保证。

## 二、算法

### 冻结双分支与记忆写入

输入为最后层未邻域池化的视觉投影、MRAD 已单位化的邻域特征、当前图的正常和异常文本、基础两类概率、源 patch 分数、源图像缓存分数与图像张量内容摘要。预测器不接收图像路径、缺陷名、GT 掩码或标签。

- 图像分数始终取原 MRAD 的 F0 路径，即 0.7 倍源缓存图像分数加 0.3 倍原热图最高 1% 的均值。实际读取命令行 k。重新用校正后热图计分只用于 coupled_image 对照。
- 对同类别已见的不同图像按预处理张量的 SHA-256 内容摘要排序，只保留最小 K 个，默认 K=32。容量未满时写入，满时若优先级低则丢弃。没有按风险决定写入，也不将已经校正的预测写回。对于相同的已见图像集合，保留的历史集合与到达顺序无关。不同顺序在同一步的已见集合一般不同，因而预测仍可能不同。
- 先查询历史并输出结果，之后才提交当前未校正的观测。历史不足 8 张，或当前摘要在库中重复时回退至 F0。已被淘汰的摘要不做全局重复检测。只对当前记忆内的重复项保证跳过。摘要顺序用于固定抽样，不用于语义相似度计算。

### 图内局部响应

以 i 为中心，R 是 5×5 去掉 3×3 的外环，边界只取有效像素。x 是逐 patch 单位化原投影，u 是 MRAD 邻域特征。定义

$$
c_i=\mathrm{norm}(\mathrm{mean}_{j\in R_i}x_j),\quad
r_i=x_i-\mathrm{mean}_{j\in R_i}x_j.
$$

$$
\theta=(T_a-T_n)/0.07,\quad
z_i=u_i^T\theta,\quad
p_i=[z_i-\mathrm{mean}_{j\in R_i}z_j]_+,\quad
e_i=[p_i-\mathrm{median}_{j\in R_i}p_j]_+.
$$

p 是相对周围的正向异常响应，e 进一步扣除了历史图附近常见的正响应幅度。存储摘要、冻结源图像风险、c、r、p、e。推理使用每张图自己的文本，不对不同图的文本互相打分。e 是空间对照量，不是严格的因果效应估计。环形上下文排除中心位置，但 ViT 自注意力和邻域池化仍可能带入中心信息。

### 历史匹配与风险分层

对当前位置 i 和历史帧 h，在半径 1 的邻域内按上下文 c 的余弦相似度找一个位置 j。匹配过程不使用中心残差或异常分数。以 0.8 为上下文相似度下限，不匹配置零且保留在分母中。匹配以后才检查中心。

$$
w_{ih}=\left[\mathrm{clip}\left(\frac{2r_i^Tr_{hj}}{\|r_i\|^2+\|r_{hj}\|^2+\epsilon},0,1\right)\right]^2,\quad
a_{ih}=1_{match}\,w_{ih}e_{hj}.
$$

实现对分母使用最小值 1e-8。方向相反、中心细节缺失、强度差异很大时证据减弱。按历史冻结源图像风险排序，下半组 L 和上半组 H 各自计算中位数，取较小者。并列风险用内容摘要打破，偶数样本取下中位数。两组不具有正常/异常标签含义。

$$
b_i=\min(\mathrm{median}_{h\in L} a_{ih},\mathrm{median}_{h\in H} a_{ih}).
$$

这一步主要防止只在高风险历史图中反复出现的缺陷被单独当作公共结构。若风险本身无区分度，两组可能仅相当于随机分组。必须查看 no_strata 对照。

### 抑制上限与后处理

设 n 是已保留帧数，m=8。若源 patch 分数和本图文本分数同时不低于 0.9，令该处修正为零。其他位置

$$
\Delta_i=\min(0.4,0.5\, n/(n+m)\,\min(p_i,b_i)),\quad
P'_i=\sigma(\operatorname{logit}(P_i)-\Delta_i).
$$

权重在 n=8、16、32 时分别是 0.5、0.667、0.8，再乘强度 0.5。满库后不继续增大。修正仅从正响应中扣除公共部分，不主动放大异常。完整概率分布通过数值稳定的 odds 修正更新，零修正保持原分数。分割热图沿用双线性插值和高斯平滑。单个 patch 概率不增加不等于所有排名改善。真实缺陷若被多数帧支持仍可能受抑制。

### 伪代码

```text
for product_stream in test_streams:
    memory = empty
    for image in product_stream:
        raw, pooled, text, P, source_patch, source_risk = frozen_MRAD(image)
        image_score = F0_image_score(P, source_risk)
        q = local_observation(raw, pooled, text, source_risk)
        shift = zeros_like(P.anomaly)
        if len(memory) >= 8 and q.uid not in memory:
            low, high = rank_split(memory, by=source_risk)
            for patch i:
                for frame h in memory:
                    j = match_by_surrounding_context(q, h, i)
                    vote[h] = 0 if unmatched else agreement(q.r[i], h.r[j]) * h.excess[j]
                common = min(lower_median(vote[low]), lower_median(vote[high]))
                if not double_alarm(P[i], source_patch[i]):
                    shift[i] = min(cap, strength * n/(n+8) * min(q.peak[i], common))
        output(image_score, smooth(upsample(subtract_log_odds(P, shift))))
        memory = bottom_K_unique_by_digest(memory union {q})
```

历史特征空间复杂度为 O(KND)，匹配时间为 O(KN(2r+1)²D)。默认 N=1369、D=768、K=32，单独 V4 库两组 FP32 向量约 257 MiB，不含主模型、对齐临时量、V3 对照和评估缓存。开启消融时同一图只前向一次。按类将各组热图写入临时文件再逐组评估，建议保留约 6 GiB 可用临时磁盘空间。

## 三、已有方法和差异边界

| 工作 | 已有思想 | V4 的区别 |
|---|---|---|
| [MRAD](https://arxiv.org/abs/2602.00522) | 源域记忆检索及动态提示 | 保留源模型，额外维护目标流的局部响应和残差，冻结分类分数 |
| [MuSc](https://arxiv.org/abs/2401.16753) | 无标注图之间的 patch 互评分 | 仅使用过去图像，估计原热图中可以扣除的重复分量 |
| [RareCLIP](https://openaccess.thecvf.com/content/ICCV2025/papers/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.pdf) | 原型 patch 记忆与 patch-图像相似度记忆估计稀有度 | 保留历史帧结构，以每图自身文本产生的局部响应为校正单位，不维护稀有度表 |
| [TSMR](https://www.mdpi.com/1424-8220/26/11/3537) | 按置信分位、文本先验与弱类别选择性更新 | 内容优先级控制写入，风险仅在读取时分层，无弱类别名单 |
| [Dual-Scale Common-Mode Suppression](https://arxiv.org/abs/2611.38044) | 少样本 DINOv2 的局部上下文移除和参考方差衰减 | V4 无需正常参考样本，使用两个风险层和空间对照限制二分类 logit 修正 |
| [Noise2Void](https://arxiv.org/abs/1811.10980) | 借助中心之外的上下文做图像去噪 | 仅借鉴先看周边、后核验中心的设计思路，V4 没有训练盲点网络 |

环形上下文、局部匹配、双高分保护与单侧修正沿用 V3。内容优先抽样、中位数、图像分支冻结和容量权重均是常规构件。值得检验的论文贡献是“历史局部空间对照 × 两个源风险层共同支持 × 未解释中心结构保护”能否改善固定误报率下的缺陷定位。这是候选方法差异，文献检索不构成首创性证明。如果 no_strata 或 no_control 相当或更好，应缩减论文主张并考虑简化模型。

## 四、运行与检查

在项目根目录执行，使用独立空目录。FunHPC 环境示例，按剩余租期从外层限制时间，避免复用已存在结果。不要把本次服务器的截止日期写入长期配置。

```bash
export PATH=/data/miniconda/envs/torch/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH=/data/research/mrad_runtime/packages
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
D=/data/research/datasets/processed/ZSAD
python -m unittest discover -s tests -v
python run_v4.py --dataset mvtec --data_path "$D/mvtec_anomaly_detection" \
  --clip_cache /data/research/mrad_runtime/clip --device cuda:0 \
  --seeds 0 1 2 3 4 --output results/v4_mvtec_new
```

| dataset | D 下目录名 | source_cache | 模型 |
|---|---|---|---|
| mvtec | mvtec_anomaly_detection | visa | test_on_mvtec.pth |
| MPDD | MPDD | visa | test_on_mvtec.pth |
| BTAD | BTech_Dataset_transformed | visa | test_on_mvtec.pth |
| visa | VisA_20220922 | mvtec | test_on_visa.pth |

MPDD、BTAD 需要显式传入 `--source_cache visa`。以上路径为服务器路径。使用 `--dry_run` 检查命令，`--only_v4` 只保留 F0 与 V4，`--online_trace` 保存逐图证据摘要。单轮可直接使用 test.py 加上 `--online --online_config configs/online_v4.json --online_ablation`，明确传入数据、权重、源域、设备、CLIP 缓存与输出目录。

| 比较 | 目的 |
|---|---|
| F0_base、V3、no_cross、V4 | 区分整体改动和 V3 交换贡献。V3/no_cross 仍用原图像门控。若对比冻结图像版本，分类直接读 F0，分割读对应变体 |
| coupled_image | 使用 V4 分割热图重新算图像分数，检查解耦是否必要 |
| no_control | 去掉历史空间扣减，使用历史 p |
| no_strata | 改成全库单一中位数 |
| no_residual | 去掉中心残差一致性 |
| no_ramp | 固定可靠系数为 1 |
| no_veto | 去掉双高分保护 |
| bank_8、bank_16、V4 | 同一个历史集合里的嵌套 8、16、32 张记忆，权重随 n 改变 |

输出 `paired_metrics.csv`、`paired_scores.csv`、`v4_run.json` 与跨顺序 `summary.csv`。开启消融和像素评价后，`growth_metrics.csv` 只比较记忆已满后的相同查询后缀，容量 0 对应 F0。若未满库或后缀缺少正负像素之一则跳过并记录日志。不同顺序后缀成员会变化，不可解释为同一测试集上随时间必然改善。容量和可靠系数同步改变，若需分离二者还要固定权重另做容量实验。

同时输出项目原始 200 阈值 AUPRO 与固定 [0,0.30] FPR 的精确分段线性积分 `pixel_aupro_fixed30`，分开报告。前者实际横轴区间可变，退化曲线返回 NaN。GT 仅用于指标与事后诊断。五轮只衡量到达顺序波动。预先固定所有超参数，单独留出未参与方法设计的目标域，报告逐类正负增量、低误报召回、重复缺陷污染和类别边界不准确时的变化。禁止使用这四个已分析测试集选择最佳类别开关或宣称独立外部验证。
