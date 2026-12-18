# 导入有序字典（用于带名字的 Sequential）
from collections import OrderedDict
# 导入类型标注工具
from typing import Tuple, Union

# 导入 numpy（用于初始化 logit_scale）
import numpy as np
# 导入 PyTorch 主库
import torch
# 导入 nn 命名空间
from torch import nn
# 原注释：from AnomalyCLIP_lib.lora import LoRA（LoRA 分支未启用）

# 定义 ResNet 的瓶颈块（Bottleneck）
class Bottleneck(nn.Module):
    # 通道扩张倍数：输出通道 = planes * 4
    expansion = 4
    # 构造函数：inplanes 输入通道，planes 中间通道，stride 步长
    def __init__(self, inplanes, planes, stride=1):
        # 调用父类构造函数
        super().__init__()

        # 原注释：所有卷积 stride 都为 1，stride>1 时用第二次卷积后的 avgpool 代替
        # 1×1 卷积：inplanes → planes，无 bias（后面接 BN）
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        # 对应 BN
        self.bn1 = nn.BatchNorm2d(planes)
        # 对应 ReLU（原地操作省显存）
        self.relu1 = nn.ReLU(inplace=True)

        # 3×3 卷积：planes → planes，padding=1 保持分辨率
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        # 对应 BN
        self.bn2 = nn.BatchNorm2d(planes)
        # 对应 ReLU
        self.relu2 = nn.ReLU(inplace=True)

        # stride>1 时用 AvgPool 下采样，否则 Identity
        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        # 1×1 卷积：planes → planes*4（扩张）
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        # 对应 BN
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        # 对应 ReLU
        self.relu3 = nn.ReLU(inplace=True)

        # 默认无下采样分支
        self.downsample = None
        # 记录步长
        self.stride = stride

        # 若需要下采样（stride>1）或通道不匹配（输入 ≠ 输出）
        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # 原注释：下采样分支前置 avgpool，后续卷积 stride 固定 1
            # 用 Sequential 定义下采样分支（键名保持与原 CLIP ResNet 一致）
            self.downsample = nn.Sequential(OrderedDict([
                # 先做 avgpool 降分辨率
                ("-1", nn.AvgPool2d(stride)),
                # 再 1×1 卷积对齐通道
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                # BN
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    # 前向：标准残差瓶颈结构
    def forward(self, x: torch.Tensor):
        # 保存输入作为残差
        identity = x

        # conv1 → bn1 → relu1
        out = self.relu1(self.bn1(self.conv1(x)))
        # conv2 → bn2 → relu2
        out = self.relu2(self.bn2(self.conv2(out)))
        # 下采样（stride>1 才实际做）
        out = self.avgpool(out)
        # conv3 → bn3（注意：这里没接 relu3）
        out = self.bn3(self.conv3(out))

        # 若存在下采样分支，残差也走一遍
        if self.downsample is not None:
            identity = self.downsample(x)

        # 残差相加
        out += identity
        # 最后接 relu3
        out = self.relu3(out)
        # 返回
        return out


# 原注释：实现 v-v 自注意力的注意力模块
# 定义改进的注意力：在原有 q-k 注意力之外，额外用 v 替代 q/k 再算一次
class Attention(nn.Module):
    # 构造函数：out_dim 输出维度，dim 输入维度，num_heads 头数，qkv_bias 是否给 qkv 加 bias
    def __init__(self, out_dim, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., settings=''):
        # 调用父类构造函数
        super().__init__()
        # 头数
        self.num_heads = num_heads
        # 每个头的维度
        head_dim = dim // num_heads
        # 缩放因子（qk_scale 未指定时用 1/sqrt(head_dim)）
        self.scale = qk_scale or head_dim ** -0.5

        # qkv 合并投影：dim → 3*dim
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # 注意力 dropout
        self.attn_drop = nn.Dropout(attn_drop)
        # 输出投影：out_dim → dim（注意：输入维度是 out_dim，与标准写法不同）
        self.proj = nn.Linear(out_dim, dim)
        # 输出 dropout
        self.proj_drop = nn.Dropout(proj_drop)
        # 记录设置字符串（未使用）
        self.settings = settings
    

    # 前向：同时计算"标准注意力"和"v-v 注意力"两路
    def forward(self, x):
        # 解包形状：B 批大小，N token 数，C 通道
        B, N, C = x.shape
        # qkv 投影后 reshape 成 [B,N,3,heads,C/heads] 再 permute 成 [3,B,heads,N,C/heads]；N：图像 Patch 的数量
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # 解包 q/k/v
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 原注释：原始路径的标准自注意力
        # 标准注意力得分 [B,heads,N,N]
        attn_ori = (q @ k.transpose(-2, -1)) * self.scale
        # softmax 归一化
        attn_ori = attn_ori.softmax(dim=-1)
        # dropout
        attn_ori = self.attn_drop(attn_ori)

        # 原注释：用 v 替换 k 和 q
        # k 替换为 v
        k = v
        # q 也替换为 v（注意：q 用的是替换后的 k）
        q = k

        # 原注释：自注意力，ResNet 上更高温度效果更好
        # v-v 注意力得分
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # softmax
        attn = (attn).softmax(dim=-1)
        # dropout
        attn = self.attn_drop(attn)

        # 标准路径输出 [B,N,C]
        x_ori = (attn_ori @ v).transpose(1, 2).reshape(B, N, C)
        # v-v 路径输出 [B,N,C]
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # 输出投影 + dropout（v-v 路径）
        x = self.proj_drop(self.proj(x))
        # 输出投影 + dropout（标准路径）
        x_ori = self.proj_drop(self.proj(x_ori))
        # 返回两路结果；原注意力机制使用在全局分支，V-V注意力机制使用在局部分支用于patch库的构建、训练、推理
        return [x, x_ori]
    
    # （以下被注释：另一版 forward，把 qkv 与 LoRA 分支相加）
    # def forward(self, x):
    #     ...
    #     qkv = qkv+qkv_lora
    #     ...

# 定义 fp16 安全的 LayerNorm（与 PromptLearner 里同名类一致）
class LayerNorm(nn.LayerNorm):
    # 文档（原文保留）
    """Subclass torch's LayerNorm to handle fp16."""

    # 前向：fp32 计算后转回原 dtype
    def forward(self, x: torch.Tensor):
        # 记录原 dtype
        orig_type = x.dtype
        # fp32 执行 LayerNorm
        ret = super().forward(x.type(torch.float32))
        # 转回原 dtype
        return ret.type(orig_type)


# 定义 QuickGELU 激活
class QuickGELU(nn.Module):
    # 前向：x * sigmoid(1.702x)
    def forward(self, x: torch.Tensor):
        # 逐元素计算
        return x * torch.sigmoid(1.702 * x)


# 定义标准 Transformer 块（视觉主干 / 文本主干通用）
class ResidualAttentionBlock(nn.Module):
    # 构造函数：d_model 宽度，n_head 头数，attn_mask 注意力掩码，design_details 设计参数
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, design_details = None):
        # 调用父类构造函数
        super().__init__()

        # 多头自注意力（PyTorch 原生实现）
        self.attn = nn.MultiheadAttention(d_model, n_head)
        # LayerNorm 1
        self.ln_1 = LayerNorm(d_model)
        # FFN：扩张 4 倍 → QuickGELU → 投影回 d_model
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        # LayerNorm 2
        self.ln_2 = LayerNorm(d_model)
        # 注意力掩码
        self.attn_mask = attn_mask

    # 定义注意力调用：根据 self.attn 类型走不同分支
    def attention(self, x: torch.Tensor):
        # 把 mask 的 dtype/device 对齐到输入
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        # 若是自定义 Attention（双路注意力）
        if isinstance(self.attn, Attention):
            # 转成 [B,N,C]（自定义 Attention 期望 batch 在前）
            x = x.transpose(0, 1)
            # 调用得到两路
            x, x_ori = self.attn(x)
            # 再转回 [N,B,C]
            return [x.transpose(0, 1), x_ori.transpose(0, 1)]
        # 否则是标准多头注意力
        else:
            # 自注意力，不需要权重
            return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    # 前向：支持单路与双路
    def forward(self, x, whole = False, ffn = False):
        # 原注释：print("xxxxx",x.shape)（debug）
        # 原注释：dual paths for blocks deeper than "d"
        # 若当前使用的是自定义 Attention（即双路分支）
        if isinstance(self.attn, Attention):
            # 若输入是 list（说明已经进入双路模式）
            if isinstance(x, list):
                # 若不需要额外 FFN
                if not ffn:
                    # 解包两路
                    x, x_ori = x
                    # 对原始路径做 LN + 注意力
                    x_res = self.attention(self.ln_1(x_ori))
                    # 解包两路注意力结果
                    x_res, x_ori_res = x_res
                    # 原始路径残差（只用 x_ori_res）
                    x_ori += x_ori_res
                    # 原始路径再过 FFN
                    x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                    # 新路径只加注意力残差（跳 FFN）
                    x += x_res # skip ffn for the new path
                    # 原注释：print('hellloooo')
                    # 返回两路
                    return [x, x_ori]
                # 若需要额外 FFN
                else:
                    # 解包两路（注意变量名带 _1）
                    x, x_ori_1 = x
                    # 对原始路径做 LN + 注意力
                    x_res = self.attention(self.ln_1(x_ori_1))
                    # 解包两路注意力结果
                    x_res, x_ori_res = x_res
                    # 原始路径残差
                    x_ori = x_ori_1 +  x_ori_res
                    # 原始路径再过 FFN
                    x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                    # 新路径加注意力残差
                    x += x_res # skip ffn for the new path
                    # 新路径再过一次完整残差 + FFN（注意：这里的 x_res 被重复使用）
                    x = x_res + x_ori_1
                    x = x + self.mlp(self.ln_2(x))
                    # 返回两路
                    return [x, x_ori]
            # 原注释：start of dual path
            # 若输入不是 list（双路起点）
            else:
                # 对输入做 LN + 注意力
                x_res = self.attention(self.ln_1(x))
                # 若返回是 list（说明确实是双路 Attention）
                if isinstance(x_res, list):
                    # 解包两路
                    x_res, x_ori_res = x_res
                    # 新路径 = 输入 + 原始路径的注意力残差
                    x_ori = x + x_ori_res
                    # 原始路径再过 FFN
                    x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                    # 新路径加自己的注意力残差
                    x += x_res
                    # 返回两路
                    return [x, x_ori]

        # 原注释：singl path before "d"
        # 单路模式（DPAM 之前的层）
        else:
            # 注意力残差
            x = x + self.attention(self.ln_1(x))
            # FFN 残差
            x = x + self.mlp(self.ln_2(x))
        # 返回单路结果
        return x

# 定义支持"可学习文本嵌入"的 Transformer 块（仅文本主干使用）
class ResidualAttentionBlock_learnable_token(nn.Module):
    # 构造函数：额外接收 text_layer 与 i（层索引）
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, design_details=None,
            text_layer=False, i = 0):
        # 调用父类构造函数
        super().__init__()

        # 多头自注意力
        self.attn = nn.MultiheadAttention(d_model, n_head)
        # LayerNorm 1
        self.ln_1 = LayerNorm(d_model)
        # FFN
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        # LayerNorm 2
        self.ln_2 = LayerNorm(d_model)
        # 注意力掩码
        self.attn_mask = attn_mask
        
        # 记录层索引
        self.i = i
        # 可学习文本嵌入的长度（每层插入几个 token）
        self.compound_prompt_nctx = design_details['learnabel_text_embedding_length']
        # 是否为文本层
        self.text_layer = text_layer
        # 是否是第一层
        if i == 0:
            # 第一层标记
            self.first_layer = True
        # 否则
        else:
            # 非第一层标记
            self.first_layer = False
    
    # 注意力调用（与 ResidualAttentionBlock 相同）
    def attention(self, x: torch.Tensor):
        # mask 对齐 dtype/device
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        # 若是自定义 Attention
        if isinstance(self.attn, Attention):
            # 转置后调用
            x = x.transpose(0, 1)
            # 得到两路
            x, x_ori = self.attn(x)
            # 转置回来
            return [x.transpose(0, 1), x_ori.transpose(0, 1)]
        # 否则标准多头注意力
        else:
            # 返回注意力输出
            return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    # 前向：输入是 [x, compound_prompts_deeper, counter] 三元组
    def forward(self, inputs):
        # 原注释：dual paths for blocks deeper than "d"
        # 若使用双路 Attention
        if isinstance(self.attn, Attention):
            # 取第一个输入
            x = inputs[0]
            # 若已是 list（双路进行中）
            if isinstance(x, list):
                # 解包两路
                x, x_ori = x
                # 对原始路径 LN + 注意力
                x_res = self.attention(self.ln_1(x_ori))
                # 解包
                x_res, x_ori_res = x_res
                # 原始路径残差
                x_ori += x_ori_res
                # 原始路径 FFN
                x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                # 新路径加残差
                x += x_res # skip ffn for the new path
                # 返回两路
                return [x, x_ori]

            # 原注释：start of dual path
            # 若不是 list（双路起点）
            else:
                # LN + 注意力
                x_res = self.attention(self.ln_1(x))
                # 若返回 list
                if isinstance(x_res, list):
                    # 解包
                    x_res, x_ori_res = x_res
                    # 新路径 = 输入 + 原始注意力残差
                    x_ori = x + x_ori_res
                    # 原始路径 FFN
                    x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                    # 新路径加自己的残差
                    x += x_res
                    # 返回两路
                    return [x, x_ori]

        # 原注释：singl path before "d"
        # 单路模式（带可学习文本嵌入的文本层）
        else:
            # 取出输入序列
            x = inputs[0]
            # 取出可学习嵌入列表
            compound_prompts_deeper = inputs[1]
            # 取出当前计数器
            counter = inputs[2]
            # 若不是第一层（第一层不需要替换 token）
            if not self.first_layer:
                # 原注释：First check if the ith layer needs compound prompts or not
                # 若还有可用的可学习嵌入
                if not (counter > len(compound_prompts_deeper) - 1):
                    # 原注释：以不同方式插入可学习 token（x -> [77, NCLS, DIM]）
                    # 取出 SOT 前缀（第 0 个 token）
                    prefix = x[:1, :, :]
                    # 取出可学习 token 之后的后缀部分
                    suffix = x[1 + self.compound_prompt_nctx:, :, :]
                    # 取当前层的可学习嵌入
                    textual_context = compound_prompts_deeper[counter]
                    # 扩展到 batch 维并转置： [n_ctx, dim] → [n_ctx, B, dim]
                    textual_context = textual_context.expand(x.shape[1], -1, -1).permute(1, 0, 2).half()
                    # 原注释：把当前层的可学习 token 拼入输入，替换掉上一层的
                    # 拼接 [prefix, 新可学习 token, suffix]
                    x = torch.cat([prefix, textual_context, suffix], dim=0)
                    # 原注释：更新计数器，下次使用下一个可学习嵌入
                    counter += 1
            # 注意力残差
            x = x + self.attention(self.ln_1(x))
            # FFN 残差
            x = x + self.mlp(self.ln_2(x))
        # 返回三元组（保持状态延续）
        return [x, compound_prompts_deeper, counter]


# 定义 Transformer：根据 text_layer 选择不同的块类型
class Transformer(nn.Module):
    # 构造函数：width 宽度，layers 层数，heads 头数，attn_mask 掩码，design_details 设计参数，text_layer 是否文本层
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None, need_weights: bool = False, design_details = None ,text_layer = False):
        # 调用父类构造函数
        super().__init__()
        # 记录宽度
        self.width = width
        # 记录层数
        self.layers = layers
        # 记录是否文本层
        self.text_layer = text_layer
        # 记录设计参数（注意拼写 deatails）
        self.design_deatails = design_details
        # 打印 text_layer 状态（debug）
        print("text_layer", self.text_layer)
        # 若是文本层且有设计参数
        if self.text_layer and (design_details is not None):
            # 用支持可学习 token 的块
            self.resblocks = nn.ModuleList([ResidualAttentionBlock_learnable_token(width, heads, attn_mask, design_details, text_layer, i=i) for i in range(layers)])
        # 否则
        else:
            # 用标准块
            self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads, attn_mask,) for i in range(layers)])

    # 原 CLIP 视觉前向（无 DAPM）
    def ori_CLIP_with_patch_forward(self, x, out_layers):
        # 层索引
        idx = 0
        # 输出 token 容器
        out_tokens = []
        # 遍历每层
        for r in self.resblocks:
            # 索引 +1
            idx += 1
            # 前向
            x = r(x)
            # 若当前层在需要输出的层列表里
            if idx in out_layers:
                # 若返回 list（双路）；
                """
                "双路"是 AnomalyCLIP 对 CLIP 视觉编码器的改造：在标准注意力（原路，保留全局语义）之外，
                额外增加一条 v·v 注意力路径（DPAM 路，提取局部异常特征），两条路并行计算，代码中 x[1] 
                取的就是与原始 CLIP 行为一致的"原路"输出2。isinstance(x, list) 就是在判断当前层是否
                经过了 DPAM(Dual-Path Attention Module) 改造。如果经过了改造，
                x 就会是一个包含两个张量的列表 [x_dpam, x_ori]
                """
                if isinstance(x, list):
                    # 取原始路径并克隆
                    out_tokens.append(x[1].clone())
                # 否则
                else:
                    # 直接克隆
                    out_tokens.append(x.clone())

        # 返回 [x,x] 与多层 token
        return [x, x], out_tokens

    # AnomalyCLIP 视觉前向（DAPM 之后）
    def AnomalyCLIP_forward(self, x, out_layers, ffn):
        # 层索引
        idx = 0
        # 输出 token 容器
        out_tokens = []
        # 遍历每层
        for r in self.resblocks:
            # 索引 +1
            idx += 1
            # 前向（传 ffn 控制是否额外 FFN）
            x = r(x, ffn = ffn)
            # 原注释：print("out_layers", out_layers, idx)（debug）
            # 若当前层在输出列表
            if idx in out_layers:
                """
                "双路"是 AnomalyCLIP 对 CLIP 视觉编码器的改造：在标准注意力（原路，保留全局语义）之外，
                额外增加一条 v·v 注意力路径（DPAM 路，提取局部异常特征），两条路并行计算，代码中 x[1] 
                取的就是与原始 CLIP 行为一致的"原路"输出2。isinstance(x, list) 就是在判断当前层是否
                经过了 DPAM(Dual-Path Attention Module) 改造。如果经过了改造，
                x 就会是一个包含两个张量的列表 [x_dpam, x_ori]
                """
                # 若返回 list（双路）
                if isinstance(x, list):
                    # 取新路径
                    out_tokens.append(x[0])
                # 否则
                else:
                    # 直接加入
                    out_tokens.append(x)
        # 返回最终状态与多层 token
        return x, out_tokens

    #TODO 统一前向
    def forward(self, x: torch.Tensor, out_layers = [6, 12, 18, 24], DPAM_layer = None, ffn = False):
        # 视觉主干前向
        if not self.text_layer:
            # 多层 token 容器
            out_tokens = []

            # 若无 DAPM 层
            if DPAM_layer is None:
                # 走原 CLIP 路径
                [x, x], out_tokens = self.ori_CLIP_with_patch_forward(x, out_layers)
                # 返回
                return [x, x], out_tokens
            # 否则
            else:
                # 走 AnomalyCLIP 路径
                x, out_tokens = self.AnomalyCLIP_forward(x, out_layers, ffn)
                # 返回
                return x, out_tokens
        # 原注释：text encoder forward
        # 原注释：ori text embedding
        # 文本层且无设计参数
        elif self.design_deatails is None:
            # 逐层前向
            for idx, r in enumerate(self.resblocks):
                # 单路
                x = r(x)
            # 返回
            return x
        # 文本层且有设计参数（可学习 token）
        elif self.design_deatails is not None:
            # 逐层前向
            for idx, r in enumerate(self.resblocks):
                # 单路（但内部走可学习 token 分支）
                x = r(x)
            # 取第一个元素（丢弃状态）
            return x[0]

    # 返回内部计算 dtype
    def get_cast_dtype(self) -> torch.dtype:
        # 取第一层 FFN 的权重 dtype
        return self.resblocks[0].mlp.c_fc.weight.dtype

# 定义视觉 Transformer（ViT）
class VisionTransformer(nn.Module):
    # 构造函数：input_resolution 输入分辨率，patch_size 块大小，width 宽度，layers 层数，heads 头数，output_dim 输出维度
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        # 调用父类构造函数
        super().__init__()
        # 记录输入分辨率
        self.input_resolution = input_resolution
        # 记录输出维度
        self.output_dim = output_dim
        # patch 嵌入卷积：把图像切成 patch 并投影到 width 维
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        # 缩放因子
        scale = width ** -0.5
        # class token 可学习参数
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        # 位置编码（含 CLS 位置）
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        # 前置 LayerNorm
        self.ln_pre = LayerNorm(width)

        # Transformer 主干（视觉层）
        self.transformer = Transformer(width, layers, heads, need_weights=True)
        # 临时 attn 占位
        self.attn = None
        # 记录宽度
        self.embed_dim = width
        # 记录头数
        self.num_heads = heads

        # 后置 LayerNorm
        self.ln_post = LayerNorm(width)
        # 输出投影矩阵（width → output_dim）;torch.randn从标准正态分布 N(0,1) 采样，形状 (width, output_dim)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))


    # DAPM 替换：把后 DPAM_layer 层（从倒数第 1 层到倒数第 DPAM_layer-1 层）的注意力替换为双路 Attention
    @torch.no_grad()
    def DAPM_replace(self, DPAM_layer):
        # 若指定了 DPAM_layer
        if DPAM_layer is not None:
            # 遍历倒数第 1 到 DPAM_layer-1 层
            for i in range(1, DPAM_layer):
                # 构造自定义 Attention
                self.attn = Attention(self.embed_dim, self.embed_dim, self.num_heads, True)
                # 原注释：print(self.attn)（debug）
                # 原注释：print(self.transformer.resblocks[-i].attn.parameters)（debug）
                # 原注释：for name, param in ...（debug）
                # 复制 qkv 权重
                self.attn.qkv.weight.data = self.transformer.resblocks[-i].attn.in_proj_weight.clone()
                # 复制 qkv bias
                self.attn.qkv.bias.data = self.transformer.resblocks[-i].attn.in_proj_bias.clone()
                # 复制输出投影权重
                self.attn.proj.weight.data = self.transformer.resblocks[-i].attn.out_proj.weight.clone()
                # 复制输出投影 bias
                self.attn.proj.bias.data = self.transformer.resblocks[-i].attn.out_proj.bias.clone()
                # 把原块中的 attn 替换为自定义 Attention
                self.transformer.resblocks[-i].attn = self.attn

    #TODO 前向：图像 → 特征（含多尺度 patch token 输出）
    @torch.no_grad()
    def forward(self, x: torch.Tensor, features_list, ori_patch = False, proj_use = True, DPAM_layer = None, ffn = False):
        # patch 嵌入：[B,3,H,W] → [B,width,grid,grid]
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        # reshape 成 [B, width, grid^2]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        # permute 成 [B, grid^2, width]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        # 拼接 CLS token：[B, 1+grid^2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        # 原位置编码的网格边长
        side = int((self.positional_embedding.shape[0] - 1) ** 0.5)
        # 当前输入的网格边长
        new_side = int((x.shape[1] - 1) ** 0.5)

        # 原注释：在推理时对变化输入尺寸更新位置编码
        # 若网格边长不一致（输入分辨率与预训练不同）
        if side != new_side:
            # 把位置编码（去掉 CLS）reshape 成 [1,width,side,side]
            new_pos = self.positional_embedding[1:, :].reshape(-1, side, side, x.shape[-1]).permute(0, 3, 1, 2)
            # 双线性插值到新尺寸
            new_pos = torch.nn.functional.interpolate(new_pos, (new_side, new_side), mode='bilinear')
            # reshape 回 [1, width, new_side^2] 再转置
            new_pos = new_pos.reshape(-1, x.shape[-1], new_side * new_side).transpose(1, 2)
            # 更新可学习位置编码（CLS 保留，patch 部分替换为插值结果）
            self.positional_embedding.data = torch.cat([self.positional_embedding[:1, :], new_pos[0]], 0)

        # 取位置编码（对齐 dtype）
        pos = self.positional_embedding.to(x.dtype)
        # 加上位置编码
        x = x + pos
        # 前置 LayerNorm
        x = self.ln_pre(x)

        # 转置成 [N, B, C]（Transformer 期望序列维在前）
        x = x.permute(1, 0, 2)  # NLD -> LND
        #TODO 走AnomalyCLIP 视觉前向（DAPM 之后）？  
        # 过 Transformer，得到Transformer最终状态与多层 patch token;
        [x, x_ori], patch_tokens = self.transformer(x, features_list, DPAM_layer = DPAM_layer, ffn = ffn)

        # 条件恒真（保持结构一致）
        if True:
            # patch token 容器
            patch_token_list = []
            # patch token 投影容器
            patch_token_proj_list = []
            # CLS token 容器
            cls_token_list = []
            # 遍历每一层的 patch token；[6, 12, 18, 24]
            for patch_token in patch_tokens:
                # 保存原始 token
                ori_pat = patch_token
                """
                ln_pre：在输入 Transformer 之前做归一化；ln_post：在 Transformer 输出之后、投影之前做归一化。
                """
                # 后置 LN + 投影（[N,B,C] → [B,N,C] → [B,N,out_dim]）;self.proj 线性投影层矩阵
                patch_token_proj = self.ln_post(patch_token.permute(1, 0, 2)) @ self.proj  # LND -> NLD
                # 后置 LN（不投影）
                patch_token = self.ln_post(patch_token.permute(1, 0, 2))
                # 去掉 CLS，只保留 patch
                patch_token_list.append(patch_token[:,1:,:])
                # CLS token 投影
                cls_token_list.append(ori_pat[0, :, :]@ self.proj)
                # patch token 投影并去掉 CLS
                patch_token_proj_list.append(patch_token_proj[:,1:,:])
            # 用容器覆盖
            patch_tokens = patch_token_list
            # 覆盖 CLS 列表，
            cls_tokens = cls_token_list

            # 返回：CLS 投影、多层 patch（未投影）、CLS 投影列表、多层 patch（投影）
            return x_ori[0, :, :]@ self.proj, patch_tokens, cls_tokens,patch_token_proj_list    


        # 原注释：return x（实际不可达）
        return x


# 导入 thop 用于计算 FLOPs（本文件中未使用）
from thop import profile
# 定义完整的 AnomalyCLIP 模型
class AnomalyCLIP(nn.Module):
    # 构造函数：把视觉/文本两个主干的超参都传进来
    def __init__(self,
                 embed_dim: int,
                 # vision
                 image_resolution: int,
                 vision_layers: Union[Tuple[int, int, int, int], int],
                 vision_width: int,
                 vision_patch_size: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 design_details = None
                 ):
        # 调用父类构造函数
        super().__init__()

        # 记录 context_length
        self.context_length = context_length

        # 若 vision_layers 是 tuple/list（说明是 ResNet 系列）
        if isinstance(vision_layers, (tuple, list)):
            # 计算视觉头数
            vision_heads = vision_width * 32 // 64
            # 构造 ModifiedResNet（本文件未定义，属外部）
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width
            )
        # 否则是 ViT
        else:
            # 计算视觉头数
            vision_heads = vision_width // 64
            # 构造 VisionTransformer
            self.visual = VisionTransformer(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim
            )

        # 构造文本 Transformer（text_layer=True，有 design_details 时用可学习 token 版本）
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(), text_layer=True, design_details=design_details
        )

        # 词表大小
        self.vocab_size = vocab_size
        # 词嵌入
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        # 文本位置编码
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        # 文本后置 LayerNorm
        self.ln_final = LayerNorm(transformer_width)

        # 文本投影（transformer_width → embed_dim）
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        # 温度参数的 log 形式
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # 初始化参数
        self.initialize_parameters()

    # 参数初始化
    def initialize_parameters(self):
        # 词嵌入正态初始化
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        # 位置编码正态初始化
        nn.init.normal_(self.positional_embedding, std=0.01)

        # 输出投影 std
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        # 注意力权重 std
        attn_std = self.transformer.width ** -0.5
        # FFN 权重 std
        fc_std = (2 * self.transformer.width) ** -0.5
        # 遍历每一层
        for block in self.transformer.resblocks:
            # 初始化注意力 in_proj
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            # 初始化注意力 out_proj
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            # 初始化 FFN 第一层
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            # 初始化 FFN 第二层
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        # 若有文本投影
        if self.text_projection is not None:
            # 初始化文本投影
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)
    # 构造因果注意力掩码（文本自回归用，视觉不用）
    def build_attention_mask(self):
        # 原注释：延迟创建因果注意力掩码，视觉 token 间是全注意力的
        # 原注释：pytorch 用加性掩码，填充 -inf
        # 创建 [context_length, context_length] 空张量
        mask = torch.empty(self.context_length, self.context_length)
        # 全部填 -inf
        mask.fill_(float("-inf"))
        # 上三角（不含对角线）置 0，形成因果掩码
        mask.triu_(1)  # zero out the lower diagonal
        # 返回掩码
        return mask

    # 属性：返回模型 dtype
    @property
    def dtype(self):
        # 取视觉 patch 卷积的权重 dtype
        return self.visual.conv1.weight.dtype

    # 图像编码入口
    def encode_image(self, image, feature_list = [], ori_patch = False, proj_use = True, DPAM_layer = None, ffn = False):
        # 调用视觉主干（ 触发的是VisionTransformer前向参数（forward，描述"这一次调用算什么"），并不是 构造参数）
        return self.visual(image.type(self.dtype), feature_list, ori_patch = ori_patch, proj_use = proj_use, DPAM_layer = DPAM_layer, ffn = ffn)


    # 标准文本编码（不带可学习 token）
    def encode_text(self, text):
        # 词嵌入
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        # 加位置编码
        x = x + self.positional_embedding.type(self.dtype)
        # 转置成 [N,B,C]
        x = x.permute(1, 0, 2)  # NLD -> LND
        # 过 Transformer
        x = self.transformer(x)
        # 转置回 [B,N,C]
        x = x.permute(1, 0, 2)  # LND -> NLD
        # 后置 LayerNorm
        x = self.ln_final(x).type(self.dtype)

        # 原注释：x.shape = [batch_size, n_ctx, transformer.width]
        # 原注释：取 EOT 位置的嵌入（EOT 是每行最大 id）
        # 用 argmax 找 EOT，取对应位置后做投影
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        # 返回文本特征
        return x

    # 可学习文本编码（带 compound prompts）
    def encode_text_learn(self, prompts, tokenized_prompts, deep_compound_prompts_text = None, normalize: bool = False):
        # 取计算 dtype
        cast_dtype = self.transformer.get_cast_dtype()
        # 解包 prompts 形状：[B, 2, 77, 768]
        batch,num_prompts,max_len ,dim = prompts.shape
        # 展平成 [B*2, 77, 768]
        prompts = prompts.reshape(batch*num_prompts,max_len,dim)
        # 原注释：x = self.token_embedding(text).to(cast_dtype)（已弃用，prompts 已嵌入）
        
        # 原注释：x = x + self.positional_embedding.to(cast_dtype)（已弃用）

        # 直接加位置编码（prompts 是嵌入好的 token 序列）
        x = prompts + self.positional_embedding.to(cast_dtype)
        # 转置成 [N=77, B*2, C]
        x = x.permute(1, 0, 2)  # NLD -> LND
        # 原注释：print("test", x.shape, len(deep_compound_prompts_text))（debug）
        # 若无 compound prompts
        if deep_compound_prompts_text is None:
            # 普通前向
            x = self.transformer(x)
        # 否则
        else:
            # 带上可学习文本嵌入前向
            x = self.transformer([x, deep_compound_prompts_text, 0])
        # 转置回 [B*2, 77, C]
        x = x.permute(1, 0, 2)  # LND -> NLD
        # 后置 LayerNorm
        x = self.ln_final(x).type(self.dtype)  # [batch_size, n_ctx, transformer.width]
        # 原注释：取 EOT 位置的嵌入
        # 把 tokenized_prompts（[2,77]）扩展成 [B,2,77] 再 reshape 成 [B*2,77]
        tokenized_prompts = tokenized_prompts.unsqueeze(0).expand(batch,-1,-1).reshape(batch*num_prompts,max_len)
        # 用 argmax 找 EOT，取对应位置后投影
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        # reshape 回 [B, 2, embed_dim] embed_dim:token数量 = 有效 Token +起始符(BOS)+结束符(EOS)
        x = x.reshape(batch,num_prompts,x.shape[-1])
        # 返回
        return x

    # 标准 CLIP 前向：图像 + 文本 → logits（图像文本相似度）
    def forward(self, image, text):
        # 图像编码
        image_features = self.encode_image(image)
        # 文本编码
        text_features = self.encode_text(text)

        # 原注释：归一化特征
        # 图像 L2 归一化
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        # 文本 L2 归一化
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # 原注释：余弦相似度作为 logits
        # 温度
        logit_scale = self.logit_scale.exp()
        # 图像-文本相似度
        logits_per_image = logit_scale * image_features @ text_features.t()
        # 文本-图像相似度（转置）
        logits_per_text = logits_per_image.t()

        # 原注释：shape = [global_batch_size, global_batch_size]
        # 返回双向 logits
        return logits_per_image, logits_per_text