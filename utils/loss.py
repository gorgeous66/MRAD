# 导入 numpy（用于判断 alpha 是否为 ndarray）
import numpy as np
# 导入 PyTorch 主库
import torch
# 导入 nn 命名空间
import torch.nn as nn
# 导入函数式接口（本文件实际未直接使用 F，属残留导入）
import torch.nn.functional as F
# 从 math 导入 exp（本文件实际未使用，属残留导入）
from math import exp

# 定义 Focal Loss（焦点损失）
class FocalLoss(nn.Module):
    # 文档字符串（原文保留，说明来源与参数）
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    # 构造函数：apply_nonlin 可选的激活函数，alpha 类别权重，gamma 聚焦指数，smooth 标签平滑值
    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        # 调用父类构造函数
        super(FocalLoss, self).__init__()
        # 保存可选的非线性函数（通常用于 sigmoid/softmax）
        self.apply_nonlin = apply_nonlin
        # 保存类别权重
        self.alpha = alpha
        # 保存聚焦指数（默认 2）
        self.gamma = gamma
        # 保存平衡类索引（alpha 为 float 时使用）
        self.balance_index = balance_index
        # 保存标签平滑值（默认 1e-5）
        self.smooth = smooth
        # 保存是否对损失取平均
        self.size_average = size_average

        # 若标签平滑值不为 None
        if self.smooth is not None:
            # 若平滑值不在 [0,1] 范围
            if self.smooth < 0 or self.smooth > 1.0:
                # 抛出 ValueError
                raise ValueError('smooth value should be in [0,1]')

    # 前向：计算 Focal Loss，logit分类打分，约定 [N, C]；target真值标签，约定 [N]
    def forward(self, logit, target):
        # 若提供了非线性函数，先对 logit 应用（⚠️ 命名是 logit，但实际期望已 softmax 的概率）
        if self.apply_nonlin is not None:
            # 应用非线性函数
            logit = self.apply_nonlin(logit)
        # 取类别数（第 1 维）
        num_class = logit.shape[1]

        # 若 logit 维度 > 2（如 (B,C,H,W)）
        if logit.dim() > 2:
            # 原注释：N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            # 把空间维展平成 1 维 → (B, C, m)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            # permute 成 (B, m, C)
            logit = logit.permute(0, 2, 1).contiguous()
            # view 成 (B*m, C)，便于后续逐元素计算，把前面所有维度压成一个批轴，只保留最后一维
            logit = logit.view(-1, logit.size(-1))
        # 若 target 是 (B,1,H,W)，去掉 channel 维
        target = torch.squeeze(target, 1)
        # 展平成 (B*H*W, 1)，与 logit 的 (B*H*W, C) 对齐
        target = target.view(-1, 1)
        # 取出 alpha
        alpha = self.alpha

        # 若 alpha 为 None（默认）
        if alpha is None:
            # 每个类别权重都是 1
            alpha = torch.ones(num_class, 1)
        # 若 alpha 是 list 或 numpy 数组
        elif isinstance(alpha, (list, np.ndarray)):
            # 断言长度等于类别数
            assert len(alpha) == num_class
            # 转成 FloatTensor 并 reshape 成 (C,1)
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            # 归一化（使权重和为 1）
            alpha = alpha / alpha.sum()
        # 若 alpha 是 float（单个标量）
        elif isinstance(alpha, float):
            # 先全 1
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            # 把 balance_index 对应的类权重设为 self.alpha
            alpha[self.balance_index] = self.alpha

        # 其它类型不支持
        else:
            # 抛出 TypeError
            raise TypeError('Not support alpha type')

        # 若 alpha 与 logit 不在同一设备
        if alpha.device != logit.device:
            # 移到同一设备
            alpha = alpha.to(logit.device)

        # 把 target 转到 CPU 并转 long（scatter_ 要求 long）
        idx = target.cpu().long()

        # 构造全 0 的 one-hot 张量 (N, C)
        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        # 用 scatter_ 把 target 位置置 1 → one-hot
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        # 若 one_hot 与 logit 设备不同
        if one_hot_key.device != logit.device:
            # 移到同一设备
            one_hot_key = one_hot_key.to(logit.device)

        # 若启用了标签平滑
        if self.smooth:
            # 把 one-hot 的 0 值钳到 smooth/(C-1)，1 值钳到 1-smooth（标准标签平滑）
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)
        # pt = 目标类别的预测概率 + smooth（防止 log(0)），[N, C] * [N, C] → [N, C] → sum 沿第 1 维（ C ）求和→ [N]
        pt = (one_hot_key * logit).sum(1) + self.smooth
        # 取 log
        logpt = pt.log()

        # 取 gamma
        gamma = self.gamma

        # 按 target 索引取出每个样本对应的类别权重
        alpha = alpha[idx]
        # squeeze 掉多余的 1 维
        alpha = torch.squeeze(alpha)
        # Focal Loss 核心公式：-α * (1-pt)^γ * log(pt)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        # 若需要对 batch 取平均
        if self.size_average:
            # 求均值
            loss = loss.mean()
        # 返回损失
        return loss


# 定义二值 Dice 损失
class BinaryDiceLoss(nn.Module):
    # 构造函数（无参数）
    def __init__(self):
        # 调用父类构造函数
        super(BinaryDiceLoss, self).__init__()

    # 前向：计算 1 - Dice 系数
    def forward(self, input, targets):
        # 原注释：获取每个批次的大小 N
        # 取 batch 大小
        N = targets.size()[0]
        # 原注释：平滑变量
        # 平滑系数（防止 0 除）
        smooth = 1
        # 原注释：将宽高 reshape 到同一纬度
        # 把 input 展平成 (N, H*W)
        input_flat = input.view(N, -1)
        # 把 target 展平成 (N, H*W)
        targets_flat = targets.view(N, -1)

        # 逐元素相乘（交集）
        intersection = input_flat * targets_flat
        # 原注释：计算 Dice 系数：(2*交集 + smooth) / (预测和 + 目标和 + smooth)
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        # 原注释：计算一个批次中平均每张图的损失
        # loss = 1 - 平均 Dice
        loss = 1 - N_dice_eff.sum() / N
        # 返回损失
        return loss
    
# 定义空间平滑正则（用于异常分数图）
def smooth(arr, lamda1):
    # 保存原数组引用（⚠️ 这里 new_array 与 arr 是同一对象）
    new_array = arr
    # 构造"向下平移一行"的空数组
    arr2 = torch.zeros_like(arr)
    # 第 0 ~ H-2 行 = arr 的第 1 ~ H-1 行（整体上移）
    arr2[:, :-1, :] = arr[:, 1:, :]
    # 最后一行 = arr 的最后一行（保持不变）
    arr2[:, -1, :] = arr[:, -1, :]

    # 构造"向右平移一列"的空数组
    new_array2 = torch.zeros_like(new_array)
    # 第 0 ~ W-2 列 = arr 的第 1 ~ W-1 列（整体左移）
    new_array2[:, :, :-1] = new_array[:, :, 1:]
    # 最后一列 = arr 的最后一列（保持不变）
    new_array2[:, :, -1] = new_array[:, :, -1]
    # 计算两个方向相邻差的平方和，除以 2
    loss = (torch.sum((arr2 - arr) ** 2) + torch.sum((new_array2 - new_array) ** 2)) / 2
    # 返回带权重的损失
    return lamda1 * loss

# 定义稀疏正则（让异常分数图在正常区域趋于 0）
def sparsity(arr, target, lamda2):
    # 若 target == 0（正常样本）
    if target == 0:
        # 损失 = 分数图的 L2 范数均值（压低所有响应）
        loss = torch.mean(torch.norm(arr, dim=0))
    # 若 target == 1（异常样本）
    else:
        # 损失 = (1 - 分数图) 的 L2 范数均值（推高所有响应，⚠️ 语义较激进）
        loss = torch.mean(torch.norm(1-arr, dim=0))
    # 返回带权重的损失
    return lamda2 * loss