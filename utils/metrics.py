# ========== 导入部分 ==========
# 从 sklearn.metrics 导入：
# auc - 计算曲线下面积
# roc_auc_score - 计算 ROC AUC
# average_precision_score - 计算 AP（平均精度）
# f1_score - 计算 F1 分数
# precision_recall_curve - 计算精确率-召回率曲线
# pairwise - 计算成对距离（本文件未使用）
from sklearn.metrics import auc, roc_auc_score, average_precision_score, f1_score, precision_recall_curve, pairwise
# 导入 NumPy 数值计算库
import numpy as np
# 从 skimage 导入 measure 模块（用于连通域分析 regionprops/label）
from skimage import measure


# ========== 定义 AUPRO 计算函数 ==========
# cal_pro_score：计算像素级 PRO（Per-Region Overlap，按区域重叠度）曲线的 AUC
# 参考 cflow-ad 实现
# masks: GT 掩码数组 [N, H, W]（二值 0/1）
# amaps: 异常图数组 [N, H, W]
# max_step: 阈值扫描步数上限（默认 200）
# expect_fpr: 计算 AUPRO 时允许的 FPR 上限（默认 0.3，即只取 FPR<0.3 的区间算 AUC）
def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    # ref: https://github.com/gudovskiy/cflow-ad/blob/master/train.py
    # 初始化二值化异常图数组，形状与 amaps 相同，类型 bool
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    # 取异常图的最小值和最大值（阈值扫描的上下界）
    min_th, max_th = amaps.min(), amaps.max()
    # 计算阈值扫描步长 delta
    delta = (max_th - min_th) / max_step
    # 初始化 PRO 值列表、FPR 值列表、阈值列表
    pros, fprs, ths = [], [], []
    # 从 min_th 到 max_th 按 delta 步长遍历阈值
    for th in np.arange(min_th, max_th, delta):
        # 将 amaps ≤ th 的位置置为 0（正常），> th 的位置置为 1（异常）
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        # 初始化当前阈值下的 PRO 列表
        pro = []
        # 遍历每张二值异常图与对应的 GT 掩码
        for binary_amap, mask in zip(binary_amaps, masks):
            # measure.label(mask) 对 GT 掩码做连通域标记；
            # measure.regionprops 提取每个连通域（区域）的属性
            for region in measure.regionprops(measure.label(mask)):
                # 取该连通域内所有坐标 (row, col)，统计预测为异常的像素数（TP 像素数）
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                # PRO 定义：每个连通域中被覆盖的比例 = TP 像素数 / 区域面积
                pro.append(tp_pixels / region.area)
        # 计算逆掩码（正常区域为 1，异常区域为 0）
        inverse_masks = 1 - masks
        # 统计正常区域中被误判为异常的像素数（FP 像素数，假正例），即inverse_masks=1，binary_amaps=1
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        # 计算 FPR = FP 像素数 / 正常像素总数
        fpr = fp_pixels / inverse_masks.sum()
        # 记录当前阈值下所有连通域 PRO 的均值
        pros.append(np.array(pro).mean())
        # 记录当前 FPR
        fprs.append(fpr)
        # 记录当前阈值
        ths.append(th)
    # 将三个列表转为 numpy 数组
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    # 筛选出 FPR < expect_fpr 的索引（限制在低误报区计算 AUC）
    idxes = fprs < expect_fpr
    # 仅保留满足条件的 FPR
    fprs = fprs[idxes]
    # 将 FPR 线性归一化到 [0,1] 区间（PRO AUC 的常见做法）
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    # 用 sklearn 的 auc 计算 (FPR, PRO) 曲线下的面积
    pro_auc = auc(fprs, pros[idxes])
    # 返回 AUPRO 分数
    return pro_auc


# ========== 图像级指标函数 ==========
# image_level_metrics：计算图像级评价指标
# results: 保存所有类别结果的字典
# obj: 当前类别名
# metric: 指标名（image-auroc / image-ap / image-f1）
def image_level_metrics(results, obj, metric):
    # 取出该类别的图像级 GT 标签列表
    gt = results[obj]['gt_sp']
    # 取出该类别的图像级预测分数列表
    pr = results[obj]['pr_sp']
    # 将 GT 转为 numpy 数组
    gt = np.array(gt)
    # 将预测分数转为 numpy 数组
    pr = np.array(pr)
    # 若指标是图像级 AUROC
    if metric == 'image-auroc':
        # 使用 sklearn 计算 ROC AUC
        performance = roc_auc_score(gt, pr)
    # 若指标是图像级 AP（平均精度）
    elif metric == 'image-ap':
        # 使用 sklearn 计算 AP
        performance = average_precision_score(gt, pr)
    # 若指标是图像级 F1
    elif metric == 'image-f1':
        # 计算精确率-召回率曲线（返回 precision、recall、thresholds）
        precision, recall, _ = precision_recall_curve(gt, pr)
        # 按 F1 = 2PR/(P+R) 逐点计算，+1e-8 避免除零
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        # 取所有有限 F1 值中的最大值作为最终 F1
        performance = np.max(f1[np.isfinite(f1)])
    # 返回计算得到的指标值
    return performance
    # 下面这行被注释：若需要打印结果到表格，可用此行（四舍五入到 1 位小数）
    # table.append(str(np.round(performance * 100, decimals=1)))


# ========== 像素级指标函数 ==========
# pixel_level_metrics：计算像素级评价指标
# results: 保存所有类别结果的字典
# obj: 当前类别名
# metric: 指标名（pixel-auroc / pixel-aupro / pixel-ap / pixel-f1）
def pixel_level_metrics(results, obj, metric):
    # 取出该类别的所有 GT 掩码（在 test.py 里已经 cat 成一个 tensor）
    gt = results[obj]['imgs_masks']
    # 取出该类别的所有异常图（在 test.py 里已经 cat 成 numpy）
    pr = results[obj]['anomaly_maps']
    # 将 GT 转为 numpy 数组
    gt = np.array(gt)
    # 将异常图转为 numpy 数组
    pr = np.array(pr)
    # 若指标是像素级 AUROC
    if metric == 'pixel-auroc':
        # 将GT和异常图分别展平为一维后用sklearn计算ROC AUC; .ravel()将多维数组展平为一维，不复制内存，例[N,518,518]→[N*268324]
        performance = roc_auc_score(gt.ravel(), pr.ravel())
    # 若指标是像素级 AUPRO
    elif metric == 'pixel-aupro':
        # 若 GT 是 4 维（如 [N,1,H,W]），去掉通道维
        if len(gt.shape) == 4:
            # squeeze 掉第 1 维
            gt = gt.squeeze(1)
        # 若异常图是 4 维（如 [N,1,H,W]），去掉通道维
        if len(pr.shape) == 4:
            # squeeze 掉第 1 维
            pr = pr.squeeze(1)
        # 调用 cal_pro_score 计算 AUPRO
        performance = cal_pro_score(gt, pr)
    # 若指标是像素级 AP
    elif metric == 'pixel-ap':
        # 将 GT 和异常图展平后用 sklearn 计算 AP
        performance = average_precision_score(gt.ravel(), pr.ravel())
    # 若指标是像素级 F1
    elif metric == 'pixel-f1':
        # 计算精确率-召回率曲线（返回精确率、召回率、对应阈值）
        precisions, recalls, thresholds = precision_recall_curve(gt.ravel(), pr.ravel())
        # 逐点计算 F1 分数，+1e-8 避免除零
        f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
        # 找出 F1 最大时对应的最佳阈值
        best_threshold = thresholds[np.argmax(f1_scores)]
        # 取所有有限 F1 值中的最大值作为最终 F1
        performance = np.max(f1_scores[np.isfinite(f1_scores)])
    # 返回计算得到的指标值
    return performance