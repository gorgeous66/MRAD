# 导入 PyTorch 主库
import torch
# 导入神经网络模块命名空间（Linear、ModuleList、Sequential 等）
import torch.nn as nn
# 导入 Transformer 编码/解码器相关类（本文件中实际未使用，属残留导入）
from torch.nn import TransformerEncoder, TransformerEncoderLayer, TransformerDecoder, TransformerDecoderLayer
# 导入函数式接口，用于 gelu/pad/avg_pool2d 等无状态操作
import torch.nn.functional as F
# 导入有序字典，用于构造带名字的 Sequential（本文件仅在注释掉的代码里使用）
from collections import OrderedDict

# 定义 QuickGELU 激活函数：CLIP 官方使用的 GELU 近似实现
class QuickGELU(nn.Module):
    # 前向：x * sigmoid(1.702x)，比精确 GELU 更快，CLIP 系列标配
    def forward(self, x: torch.Tensor):
        # 逐元素计算 x * sigmoid(1.702 * x)
        return x * torch.sigmoid(1.702 * x)

# 定义 AnomalyMLP：把两路 patch 特征分别投影后堆叠成 (B,2,C)，作为 prompt 偏置
    # 构造函数：d_model 为特征维度（ViT-L/14 为 768）
class AnomalyMLP(nn.Module):
    def __init__(self, d_model=768):
        # 调用父类构造函数（必须）.
        super().__init__()
        # 第一路线性投影：768 → 768（对应"正常"头），(B, d_model)
        self.mlp1 = nn.Linear(d_model, d_model)
        # 第二路线性投影：768 → 768（对应"异常"头）
        self.mlp2 = nn.Linear(d_model, d_model)
    # 前向：分别用两个线性层投影两路输入，再在 dim=1 上堆叠
    def forward(self, patch_emb1,patch_emb2): 
        # 预测目标角度（历史注释，与当前语义不符）
        # 两路输出(B, d_model) stack 变成 (B, 2, d_model)，第 0 通道对应 mlp1、
        # 第 1 通道对应 mlp2，dim=1 的含义就是“新轴插在第 1 个位置”
        return torch.stack([self.mlp1(patch_emb1), self.mlp2(patch_emb2)], dim=1)
# （以下整段被注释：另一版更深的 AnomalyMLP，用 4 倍扩张 + QuickGELU + 投影回原维度）
# class AnomalyMLP(nn.Module):
#     def __init__(self, d_model=768):
#         super().__init__()
#         # 流形学习网络
#         self.mlp1 = nn.Sequential(OrderedDict([
#             ("c_fc", nn.Linear(d_model, d_model * 4)),
#             ("gelu", QuickGELU()),
#             ("c_proj", nn.Linear(d_model * 4, d_model))
#         ]))
#         self.mlp2 = nn.Sequential(OrderedDict([
#             ("c_fc", nn.Linear(d_model, d_model * 4)),
#             ("gelu", QuickGELU()),  
#             ("c_proj", nn.Linear(d_model * 4, d_model))]))
#
#     def forward(self, patch_emb): 
#         # 预测目标角度
#         return torch.stack([self.mlp1(patch_emb), self.mlp2(patch_emb)], dim=1)

# 定义 MLP：图像级分类用，两路线性投影，但**不堆叠**而是分别返回
class MLP(nn.Module):
    # 构造函数：d_model 默认 768
    def __init__(self, d_model=768):
        # 调用父类构造函数
        super().__init__()
        # 第一路线性投影：768 → 768
        self.mlp1 = nn.Linear(d_model, d_model)
        # 第二路线性投影：768 → 768
        self.mlp2 = nn.Linear(d_model, d_model)
        # （以下被注释：4 倍扩张 + QuickGELU 的深版 MLP，与上面 AnomalyMLP 的注释版同构）
        # self.mlp1 = nn.Sequential(OrderedDict([
        #     ("c_fc", nn.Linear(d_model, d_model * 4)),
        #     ("gelu", QuickGELU()),
        #     ("c_proj", nn.Linear(d_model * 4, d_model))
        # ]))
        # self.mlp2 = nn.Sequential(OrderedDict([
        #     ("c_fc", nn.Linear(d_model, d_model * 4)),
        #     ("gelu", QuickGELU()),  
        #     ("c_proj", nn.Linear(d_model * 4, d_model))]))
    # 前向：两路输入分别投影，**以元组返回**（不是 stack）
    def forward(self, emb1, emb2):
        # TODO emb1和emb2分别是什么 ，全局或者补丁特征，具体哪一个对应要看后面
        # （后面说1是补丁，2是缓存特征，mrad.py的compute_patch_socre、249）
        """
        emb1（通常对应原路提取的全局特征）经过 mlp1 投影，去和“正常文本提示（ gn）”对齐。
        emb2（通常对应异常特征或 DPAM 路聚合的特征）经过 mlp2 投影，去和“异常文本提示（ g a）”对齐。
        """
        # 返回 (mlp1(emb1), mlp2(emb2))，形状各为 (B, d_model)，
        return self.mlp1(emb1), self.mlp2(emb2)

# 定义 Projector：多分支单层线性投影（每路一个 Linear）
class Projector(nn.Module):
    # 构造函数：dim_in 输入维度，dim_out 输出维度，length 分支数
    def __init__(self, dim_in, dim_out, length):
        # 调用父类构造函数
        super(Projector, self).__init__()
        # 用 ModuleList 存 length 个独立 Linear
        # （不是 Sequential，需要按下标选;并列：只是存放，自己决定用哪个,不像Sequential串联，上一个的输出喂给下一个）
        self.fc = nn.ModuleList([nn.Linear(dim_in, dim_out) for _ in range(length)])
        # self.apply(weights_init)（权重初始化被注释掉了）
    # 前向：用 idx 指定走哪一路分支
    def forward(self, emb,idx):
        # 取第 idx 个 Linear 对 emb 做投影
        return self.fc[idx](emb)

# 定义 Projector_multi_layer：多分支、每分支可多层（带激活）的投影器
class Projector_multi_layer(nn.Module):
    # 构造函数：depth 控制每分支层数（至少 1），activation 为中间激活函数类
    def __init__(self, dim_in, dim_out, length, depth=1, activation=nn.ReLU):
        # 调用父类构造函数
        super(Projector_multi_layer, self).__init__()
        # 把 depth 下限钳到 1，避免 0 层分支
        self.depth = max(1, depth)
        # 保存输入维度
        self.dim_in = dim_in
        # 保存输出维度
        self.dim_out = dim_out
        # 保存激活函数类（注意是类而不是实例）
        self.activation = activation
        # 构造 length 个分支，每个分支是一段 Sequential
        self.fc = nn.ModuleList([self._build_branch() for _ in range(length)])

    # 内部方法：构造单个分支的多层感知机
    def _build_branch(self):
        # 收集层列表
        layers = []
        # 起始输入维度
        in_dim = self.dim_in
        # 逐层堆叠
        for layer_idx in range(self.depth):
            # 每层输出维度都固定为 dim_out（第一层即完成维度变换）
            out_dim = self.dim_out
            # 加一个线性层
            layers.append(nn.Linear(in_dim, out_dim))
            # 若不是最后一层，加激活函数（最后一层不加，保持线性输出）
            if layer_idx != self.depth - 1:
                # 实例化激活函数（这里是 ReLU()）
                layers.append(self.activation())
            # 下一层输入维度 = 本层输出维度
            in_dim = out_dim
        # 包成 Sequential 返回
        return nn.Sequential(*layers)

    # 前向：按下标选分支
    def forward(self, emb, idx):
        # 用第 idx 个分支对 emb 做前向
        return self.fc[idx](emb)

# 定义参数初始化函数（供 model.apply 使用）
def weights_init(m):
    # 取模块类名，用字符串匹配判断类型
    classname = m.__class__.__name__
    # 线性层
    if classname.find('Linear') != -1:
        # 权重按 N(0, 0.02) 初始化
        m.weight.data.normal_(0.0, 0.02)
        # 偏置置 0
        m.bias.data.fill_(0)
    # BatchNorm 层
    elif classname.find('BatchNorm') != -1:
        # 权重按 N(1.0, 0.02) 初始化（均值 1、标准差 0.02）
        m.weight.data.normal_(1.0, 0.02)
        # 偏置置 0
        m.bias.data.fill_(0)
    # LayerNorm 层
    elif classname.find('LayerNorm') != -1:
        # 权重置 1
        m.weight.data.fill_(1)
        # 偏置置 0
        m.bias.data.fill_(0)
    # 卷积层
    elif classname.find('Conv') != -1:
        # 权重按 N(0, 0.02) 初始化
        m.weight.data.normal_(0.0, 0.02)
        # 偏置置 0
        m.bias.data.fill_(0)

# 定义"带反射填充"的平均池化：保持分辨率不变
def avg_pool2d_reflect(x, k):
    # 文档字符串（原文保留）
    """
    x : (B, C, H, W)
    k : kernel_size，必须为奇数才能“same”输出
    返回与 x 同分辨率的镜像平均池化
    """
    # 计算每侧需要的填充宽度
    pad = k // 2  # 与零填充写法一致
    # F.pad 接收顺序是 (left, right, top, bottom)
    # 用反射模式在四边各填 pad，避免零填充引入人工边界
    x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    # stride=1、padding=0 的均值池化，输出分辨率与填充后的输入相同 → 等价"same"
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=0)

# ⚠️ 定义重复：与上一个同名函数完全一致（后定义覆盖前定义，功能无差异）
def avg_pool2d_reflect(x, k):
    # 文档字符串（原文保留，与上一份相同）
    """
    x : (B, C, H, W)
    k : kernel_size，必须为奇数才能“same”输出
    返回与 x 同分辨率的镜像平均池化
    """
    # 计算填充宽度
    pad = k // 2  # 与零填充写法一致
    # F.pad 接收顺序是 (left, right, top, bottom)
    # 反射填充
    x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    # 均值池化
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=0)

# 定义多尺度邻域平均：对每个 token 做 1×1、3×3、5×5 平均池化后取均值
def average_neighbor(x, K=(1, 3, 5)):
    # 文档字符串（原文保留）
    """
    对每个 token 做 1×1、3×3、5×5 平均池化并叠加（取均值）
    输入  : (B, N, C)  其中 N = H*W，H=W=sqrt(N)
    输出  : 同形状 (B, N, C)
    """
    # 解包形状：B 批大小，N token 数，C 通道数
    B, N, C = x.shape
    # 由 token 数开平方推断网格边长（如 1369 → 37）
    H = W = int(N ** 0.5)
    # 把 (B,N,C)→ (B,C,N)转成 (B,C,H,W) 以便做 2D 池化
    x = x.transpose(1, 2).reshape(B, C, H, W)  # -> (B, C, H, W)

    # 收集各尺度池化结果
    outs = []
    # 遍历每个窗口尺寸
    for k in K:  # 多尺度窗口
        # outs.append(avg_pool2d_reflect(x, k))（反射填充版被注释）
        # 实际使用：零填充的平均池化（padding=k//2 保持分辨率）
        outs.append(F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2))
    # 多尺度结果逐元素求平均
    out = sum(outs) / len(outs)  # 元素级平均叠加
    # 还原成 (B,C,H,W) → (B,C,N) → (B,N,C);  .flatten(2)从第 2 维开始展平
    out = out.flatten(2).transpose(1, 2)  # -> (B, N, C)
    # 返回同形状的平滑结果
    return out