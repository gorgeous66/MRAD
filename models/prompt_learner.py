# 导入 os（本文件实际未使用，残留导入）
import os
# 导入类型标注工具：Union（联合类型）、List（列表类型）
from typing import Union, List
# 导入版本解析工具，用于按 PyTorch 版本决定 token 的 dtype
from pkg_resources import packaging
# 导入 PyTorch 主库
import torch
# 导入 numpy（本文件实际未使用，残留导入）
import numpy as np
# 从 AnomalyCLIP_lib 导入简易分词器，并重命名为 _Tokenizer
from AnomalyCLIP_lib.simple_tokenizer import SimpleTokenizer as _Tokenizer
# from open_clip import tokenizer（旧依赖路径，已弃用）
# simple_tokenizer = tokenizer.SimpleTokenizer()
# 导入 deepcopy，用于克隆 Layer（_get_clones）
from copy import deepcopy
# 导入 nn 命名空间
import torch.nn as nn
# 导入 OrderedDict，用于带名字构造 Sequential（self.mlp）
from collections import OrderedDict
# 实例化全局分词器对象
_tokenizer = _Tokenizer()

# 定义 fp16 安全的 LayerNorm：内部用 fp32 计算，再转回原 dtype
class LayerNorm(nn.LayerNorm):
    # 文档：继承 torch 的 LayerNorm 以支持 fp16（原文保留）
    """Subclass torch's LayerNorm to handle fp16."""

    # 前向：记录原 dtype → 升到 fp32 计算 → 转回原 dtype
    def forward(self, x: torch.Tensor):
        # 保存输入 dtype（通常是 fp16）
        orig_type = x.dtype
        # 用 fp32 执行标准 LayerNorm（避免 fp16 下的数值不稳定）
        ret = super().forward(x.type(torch.float32))
        # 把结果转回原 dtype
        return ret.type(orig_type)


# 定义 QuickGELU：CLIP 官方使用的 GELU 近似
class QuickGELU(nn.Module):
    # 前向：x * sigmoid(1.702x)
    def forward(self, x: torch.Tensor):
        # 逐元素计算近似 GELU
        return x * torch.sigmoid(1.702 * x)

# 定义分词函数：把字符串（列表）转成 [N, context_length] 的 token 张量；参数 texts 既可以传单个字符串，也可以传字符串列表。简单来说就是 给人看的字符变为PyTorch 张量
# TODO context_length:每个词用77个维度表示？不是，而是token 序列长度，不足补零、超长截断
def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    # 文档字符串（原文保留，说明参数/返回值）
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    # 若传入的是单个字符串，包成单元素列表，统一按列表处理
    if isinstance(texts, str):
        # 包装为列表
        texts = [texts]

    # 从分词器词表中取出 <|startoftext|> 的 id（即 SOT）
    sot_token = _tokenizer.encoder["<|startoftext|>"]
    # 取出 <|endoftext|> 的 id（即 EOT）
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    # 对每段文本：SOT + 编码结果 + EOT
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    # 若 torch 版本 < 1.8.0
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        # 用 long 型（旧版 index_select 要求 long）
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    # 否则
    else:
        # 用 int 型（新版可以）
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    # 逐条填充到 result 中
    for i, tokens in enumerate(all_tokens):
        # 若 token 数超出 context_length
        if len(tokens) > context_length:
            # 若允许截断
            if truncate:
                # 截到 context_length
                tokens = tokens[:context_length]
                # 把最后一个 token 强制改为 EOT
                tokens[-1] = eot_token
            # 不允许截断则报错
            else:
                # 抛出运行时错误，提示文本过长
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        # 把当前 token 序列写入第 i 行（前面不足的位置保持 0，即 padding）
        result[i, :len(tokens)] = torch.tensor(tokens)

    # 返回 [N, context_length] 的 token 张量
    return result

# 定义提示集成函数：用多个 prompt 模板生成图文对齐的文本特征（本文件定义但训练脚本未调用）
def encode_text_with_prompt_ensemble(model, texts, device):
    # 正常样本的 prompt 模板（'{}' 会被替换成类别名）
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect', '{} without damage']
    # 异常样本的 prompt 模板
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    # 两组模板合在一起
    prompt_state = [prompt_normal, prompt_abnormal]
    # 一大串"拍照场景"模板（来自 CLIP 的 prompt ensemble 技巧，用于提升泛化）
    prompt_templates = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.', 'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.', 'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.', 'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.', 'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a photo of the small {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.', 'this is the {} in the scene.', 'this is one {} in the scene.']

    # 收集正常/异常两类的文本特征
    text_features = []
    # 对 normal / abnormal 两组分别处理
    for i in range(len(prompt_state)):
        # 用类别名 texts[0] 填充当前组的所有状态模板
        prompted_state = [state.format(texts[0]) for state in prompt_state[i]]
        # 初始化句子列表
        prompted_sentence = []
        # 把每个状态句子再套上所有拍照模板
        for s in prompted_state:
            # 遍历所有拍照模板
            for template in prompt_templates:
                # 模板 format 后加入句子列表
                prompted_sentence.append(template.format(s))
        # 统一分词成 [N, 77]
        prompted_sentence = tokenize(prompted_sentence)
        # 用 CLIP 文本编码器编码，得到 [N, 768]
        class_embeddings = model.encode_text(prompted_sentence.to(device))
        # L2 归一化
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        # 对所有模板的嵌入取均值（这就是 prompt ensemble）
        class_embedding = class_embeddings.mean(dim=0)
        # 再归一化
        class_embedding /= class_embedding.norm()
        # 收集该类的文本特征
        text_features.append(class_embedding)

    # stack 成 [2, 768] 再转置为 [768, 2]，并移到设备
    text_features = torch.stack(text_features, dim=1).to(device).t()

    # 返回 [768, 2] 的文本特征（正常/异常两列）
    return text_features


# 定义模块克隆工具：把同一个 module deepcopy N 份
def _get_clones(module, N):
    # 返回 N 份独立副本构成的 ModuleList
    return nn.ModuleList([deepcopy(module) for i in range(N)])

# 定义可学习提示学习器：生成"正常/异常"两组带动态偏置的 prompt
class AnomalyCLIP_PromptLearner(nn.Module):
    # 构造函数：clip_model 提供 dtype/词嵌入，design_details 提供 prompt 结构与深度
    def __init__(self, clip_model, design_details):
        # 调用父类构造函数
        super().__init__()
        # 固定只有一个类别名 "object"（异常检测是"通用目标"，不区分产品）
        classnames = ["object"]
        # 类别数（=1）
        self.n_cls = len(classnames)
        # 可学习 prompt 的 token 数（默认 12）
        self.n_ctx = design_details["Prompt_length"]
        # 正常组上下文长度
        n_ctx_pos = self.n_ctx
        # 异常组上下文长度
        n_ctx_neg = self.n_ctx
        # 文本编码器中间层可学习的 token 数（默认 4）
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"] 
        # 初始化文本（空串表示走随机初始化）
        ctx_init_pos = ""
        # 异常组初始化文本（空串）
        ctx_init_neg = ""
        # 取 CLIP 内部计算 dtype（fp16 / fp32），保证参数 dtype 一致
        dtype = clip_model.transformer.get_cast_dtype()

        # 取 text embedding 维度（ViT-L/14 = 768）
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # 保存类别名（无实际作用）
        self.classnames = classnames

        # 正常状态模板：只有 "{}"
        self.state_normal_list = [
            "{}",
        ]

        # 异常状态模板：只有 "damaged {}"
        self.state_anomaly_list = [
            "damaged {}",
        ]
        # 正常模板数量
        normal_num = len(self.state_normal_list)
        # 异常模板数量
        anormaly_num = len(self.state_anomaly_list)
        # 保存下来供后续使用
        self.normal_num = normal_num
        self.anormaly_num = anormaly_num

        # 若提供了初始化文本（本例为空，不走此分支）
        if ctx_init_pos and ctx_init_neg:
            # 把下划线替换成空格（便于分词）
            ctx_init_pos = ctx_init_pos.replace("_", " ")
            # 异常组同理
            ctx_init_neg = ctx_init_neg.replace("_", " ")
            # 用词数作为实际 ctx 长度
            n_ctx_pos = len(ctx_init_pos.split(" "))
            # 异常组同理
            n_ctx_neg = len(ctx_init_neg.split(" "))
            # 把初始化文本分词
            prompt_pos = tokenize(ctx_init_pos)
            # 异常组同理
            prompt_neg = tokenize(ctx_init_neg)
            # 不建图
            with torch.no_grad():
                # 取正常组的 token 嵌入
                embedding_pos = clip_model.token_embedding(prompt_pos).type(dtype)
                # 取异常组的 token 嵌入
                embedding_neg = clip_model.token_embedding(prompt_neg).type(dtype)
            # 切掉 SOT/EOT 部分，得到可学习的 ctx 向量（正常）
            ctx_vectors_pos = embedding_pos[0, 1: 1 + n_ctx_pos, :]
            # 异常组同理
            ctx_vectors_neg = embedding_neg[0, 1: 1 + n_ctx_neg, :]
            # 记录 prompt 前缀文本（正常）
            prompt_prefix_pos = ctx_init_pos
            # 记录 prompt 前缀文本（异常）
            prompt_prefix_neg = ctx_init_neg
            # 条件恒真（保持结构一致，方便以后切换）
            if True:
                # 正常组的容器
                ctx_vectors_pos_ = []
                # 异常组的容器
                ctx_vectors_neg_ = []
                # 对每个类别复制一份
                for _ in range(self.n_cls):
                    # 深拷贝正常 ctx
                    ctx_vectors_pos_.append(deepcopy(ctx_vectors_pos))
                    # 深拷贝异常 ctx
                    ctx_vectors_neg_.append(deepcopy(ctx_vectors_neg))
                # 堆叠成 [n_cls, n_ctx, dim]
                ctx_vectors_pos = torch.stack(ctx_vectors_pos_, dim=0)
                # 异常组同理
                ctx_vectors_neg = torch.stack(ctx_vectors_neg_, dim=0)

        # 否则走随机初始化
        else:
            # Random Initialization
            # 条件恒真（保持结构一致）
            if True:
                # 打印提示
                print("Initializing class-specific contexts")
                # 正常组可学习 ctx：[n_cls, normal_num, n_ctx, dim]
                ctx_vectors_pos = torch.empty(self.n_cls, self.normal_num, n_ctx_pos, ctx_dim, dtype=dtype)
                # 异常组可学习 ctx：[n_cls, anormaly_num, n_ctx, dim]
                ctx_vectors_neg = torch.empty(self.n_cls, self.anormaly_num, n_ctx_neg, ctx_dim, dtype=dtype)
            # 否则（本例不走）
            else:
                # 打印提示
                print("Initializing a generic context")
                # 通用 ctx（所有类别共享）
                ctx_vectors_pos = torch.empty(n_ctx_pos, ctx_dim, dtype=dtype)
                # 通用 ctx（异常）
                ctx_vectors_neg = torch.empty(n_ctx_neg, ctx_dim, dtype=dtype)
            # 正态初始化正常组 ctx，这个张量填成均值为 0、标准差 0.02 的正态分布随机数
            nn.init.normal_(ctx_vectors_pos, std=0.02)
            # 正态初始化异常组 ctx
            nn.init.normal_(ctx_vectors_neg, std=0.02)
            # 拼出形如 "X X X ... X" 的占位前缀（正常）
            prompt_prefix_pos = " ".join(["X"] * n_ctx_pos)
            # 同理（异常）
            prompt_prefix_neg = " ".join(["X"] * n_ctx_neg)
        # 记录可学习文本嵌入深度（默认 9）
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]
        # 构造 8 个可学习参数（每个 [text_encoder_n_ctx, ctx_dim]，单个参数是 (4, 768)，即“4 个可学习的 512 维向量”），插入到 transformer 中间层
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
                                                      for _ in range(self.compound_prompts_depth - 1)])
        # 对每个可学习参数做正态初始化
        for single_para in self.compound_prompts_text:
            # 打印形状（debug）
            print("single_para", single_para.shape)
            # 正态初始化
            nn.init.normal_(single_para, std=0.02)

        # 构造单层线性（768 → 896，对应 ViT-L/14 的宽度）
        single_layer = nn.Linear(ctx_dim, 896)
        # 克隆出 depth-1=8 个独立副本（每个中间层一个投影）
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        # 把 ctx 注册为可学习参数（正常）
        self.ctx_pos = nn.Parameter(ctx_vectors_pos)  # to be optimized
        # 把 ctx 注册为可学习参数（异常）
        self.ctx_neg = nn.Parameter(ctx_vectors_neg)  # to be optimized

        # 把类别名中的下划线替换为空格
        classnames = [name.replace("_", " ") for name in classnames]
        # 计算每个类别名的 token 长度
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        # 记录模型宽度（768）
        d_model = 768
        # 构造一个小 MLP（4 倍扩张 + QuickGELU + 投影回 768），本类中定义但未使用
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))

        # 构造完整的正常 prompt 文本："X X ... X object."
        prompts_pos = [prompt_prefix_pos +  " " + template.format(name)+ "." for template in self.state_normal_list for name in classnames]
        # 构造完整的异常 prompt 文本："X X ... X damaged object."
        prompts_neg = [prompt_prefix_neg +  " " + template.format(name)+ "." for template in self.state_anomaly_list for name in classnames]

        # 正常组 tokenized 结果容器
        tokenized_prompts_pos = []
        # 异常组容器
        tokenized_prompts_neg = []
     
        # 对每条正常 prompt 分词
        for p_pos in prompts_pos:
            # 加入容器，tokenize返回 [N, context_length] 的 token 张量，此N （应该）= 前缀数量（1）+ 本体文本个数（1） +后缀数量（1）
            tokenized_prompts_pos.append(tokenize(p_pos))
        # 对每条异常 prompt 分词
        for p_neg in prompts_neg:
            # 加入容器
            tokenized_prompts_neg.append(tokenize(p_neg))
        # 拼接成 [normal_num * n_cls, 77],[提示模板（或提示变体）的条数 * 类别数,token 序列长度]
        tokenized_prompts_pos = torch.cat(tokenized_prompts_pos)
        # 异常组同理
        tokenized_prompts_neg = torch.cat(tokenized_prompts_neg)
        # 生成相应的 text embedding
        # 不建图
        with torch.no_grad():
            # TODO 正常组的 token 嵌入 [N, 77, 768]，N应该是normal_num, n_cls？
            embedding_pos = clip_model.token_embedding(tokenized_prompts_pos).type(dtype)
            # 异常组的 token 嵌入
            embedding_neg = clip_model.token_embedding(tokenized_prompts_neg).type(dtype)
            # 解包形状
            n, l, d = embedding_pos.shape
            # 打印形状（debug）
            print("embedding_pos", embedding_pos.shape)
            # 重塑成 [normal_num, n_cls, 77, 768] 再 permute 成 [n_cls, normal_num, 77, 768]
            embedding_pos = embedding_pos.reshape(normal_num, self.n_cls, l, d).permute(1, 0, 2, 3)
            # 异常组同理
            embedding_neg = embedding_neg.reshape(anormaly_num, self.n_cls, l, d).permute(1, 0, 2, 3)


        # 注册正常组的 SOT 前缀 token（固定不训练），切出“第一个 token”的向量（embedding_pos[:, :, :1, :]，
        # 从 [normal_num, n_cls, 77, 768] 变成 [normal_num, n_cls, 1, 768]），然后把它注册成模块的 buffer（token_prefix_pos）
        self.register_buffer("token_prefix_pos", embedding_pos[:, :, :1, :] )
        # 注册正常组的 EOT+padding 后缀 token，n_ctx_pos=12
        self.register_buffer("token_suffix_pos", embedding_pos[:, :,1 + n_ctx_pos:, :])
        # 异常组的 SOT 前缀
        self.register_buffer("token_prefix_neg", embedding_neg[:,:, :1, :])
        # 异常组的 EOT+padding 后缀
        self.register_buffer("token_suffix_neg", embedding_neg[:, :, 1 + n_ctx_neg:, :])

        # 取 tokenized 结果的形状
        n, d = tokenized_prompts_pos.shape
        # 正常组 tokenized 重塑成 [n_cls, normal_num, 77]
        tokenized_prompts_pos = tokenized_prompts_pos.reshape(normal_num, self.n_cls, d).permute(1, 0, 2)

        # 取异常组 tokenized 形状
        n, d = tokenized_prompts_neg.shape
        # 异常组同理
        tokenized_prompts_neg = tokenized_prompts_neg.reshape(anormaly_num, self.n_cls, d).permute(1, 0, 2)

        # 保存 ctx 长度
        self.n_ctx_pos = n_ctx_pos
        # 保存异常 ctx 长度
        self.n_ctx_neg = n_ctx_neg
        # tokenized_prompts = torch.cat([tokenized_prompts_pos, tokenized_prompts_neg], dim=0)  # torch.Tensor
        # 注册正常组 tokenized（固定不训练）
        self.register_buffer("tokenized_prompts_pos", tokenized_prompts_pos)
        # 注册异常组 tokenized
        self.register_buffer("tokenized_prompts_neg", tokenized_prompts_neg)
        # 打印形状（debug）
        print("tokenized_prompts shape", self.tokenized_prompts_pos.shape, self.tokenized_prompts_neg.shape)



    # 前向：把 bias 加到 ctx 上，拼成完整 prompt（含 SOT/EOT），返回 (prompts, tokenized, compound)
    def forward(self, cls_id =None,bias=None):
        
        # 解包 bias 形状：[B, 2, 768]
        batch, n, d_model = bias.shape
        # 正常组偏置：[B, 768]→[B, 1, 1, 768]（在 dim=1、2 上插入两个单维，便于广播到 n_ctx 维）
        bia_pos = bias[:,0,:].unsqueeze(1).unsqueeze(2)    
        # 异常组偏置：[B, 1, 1, 768]
        bia_neg = bias[:,1,:].unsqueeze(1).unsqueeze(2)

        # 正常 ctx 加上偏置（广播成 [B, n_cls, n_ctx, 768]）
        ctx_pos = self.ctx_pos + bia_pos
        # 原注释（已被注释：另一版只给后 6 个 token 加偏置的实验代码）
        # ctx_pos = self.ctx_pos
        # ctx_pos = ctx_pos.expand(bia_pos.shape[0], -1, -1, -1).clone()  # [B, 1, 12, 768]
        # # # 分离前6和后6
        # ctx_pos_front = ctx_pos[:, :, :6, :]          # 不加偏置的前6
        # ctx_pos_back = ctx_pos[:, :, 6:, :] + bia_pos # 后6加偏置
        # # # 拼接回来
        # ctx_pos = torch.cat([ctx_pos_front, ctx_pos_back], dim=2)  # [B, 1, 12, 768]

        # 异常 ctx 加偏置
        ctx_neg = self.ctx_neg + bia_neg
        # 原注释（同上的旧实验版，已注释）
        # ctx_neg = self.ctx_neg
        # ctx_neg = ctx_neg.expand(bia_neg.shape[0], -1, -1, -1).clone()  # [B, 1, 12, 768]       
        # ctx_neg_front = ctx_neg[:, :, :6, :]          # 不加偏置的前6
        # ctx_neg_back = ctx_neg[:, :, 6:, :] + bia_neg # 后6加偏置
        # ctx_neg = torch.cat([ctx_neg_front, ctx_neg_back], dim=2)  # [B, 1, 12, 768]

        # print("shape", ...)（debug）
        # 正常组 SOT 前缀，广播成 [B, 1, 1, 768]
        prefix_pos = self.token_prefix_pos.expand(batch,1,1,768)
        # 异常组 SOT 前缀
        prefix_neg = self.token_prefix_neg.expand(batch,1,1,768)
        # 正常组后缀，广播成 [B, 1, 64, 768]
        suffix_pos = self.token_suffix_pos.expand(batch,1,64,768)
        # 异常组后缀
        suffix_neg = self.token_suffix_neg.expand(batch,1,64,768)

        # print(prefix_pos.shape, prefix_neg.shape)（debug）

        # 拼接正常组 prompt：[B, 1, 77, 768]
        prompts_pos = torch.cat(
            [
                # N(the number of template), 1, dim
                # SOT 前缀 [B, 1, 1, 768]
                prefix_pos,  # (n_cls, 1, dim)
                # 正常 ctx [B, 1, 12, 768]
                ctx_pos,  # (n_cls, n_ctx, dim)
                # 后缀 [B, 1, 64, 768]
                suffix_pos,  # (n_cls, *, dim)
            ],
            # 在 token 维（dim=2）拼接
            dim=2,
        )

        # 拼接异常组 prompt
        prompts_neg = torch.cat(
            [
                # 异常 SOT
                prefix_neg,  # (n_cls, 1, dim)
                # 异常 ctx
                ctx_neg,  # (n_cls, n_ctx, dim)
                # 异常后缀
                suffix_neg,  # (n_cls, *, dim)
            ],
            # 在 token 维拼接
            dim=2,
        )
        # 解包正常 prompt 形状 [B, 1, 77, 768]
        _, _, l, d = prompts_pos.shape
        # 展平成 [B, 77, 768]
        prompts_pos = prompts_pos.reshape(-1, l, d)
        # 解包异常 prompt 形状
        _, _, l, d = prompts_neg.shape
        # 展平成 [B, 77, 768]
        prompts_neg = prompts_neg.reshape(-1, l, d)
        # 堆叠成 [B, 2, 77, 768]（dim=1 为正常/异常）
        prompts = torch.stack([prompts_pos, prompts_neg], dim=1)
        

        # 解包 tokenized 正常组形状（[1, 1, 77]）
        _, l, d = self.tokenized_prompts_pos.shape
        # 展平成 [1, 77]
        tokenized_prompts_pos = self.tokenized_prompts_pos.reshape(-1,  d)
        # 解包 tokenized 异常组形状
        _, l, d = self.tokenized_prompts_neg.shape
        # 展平成 [1, 77]
        tokenized_prompts_neg = self.tokenized_prompts_neg.reshape(-1,  d)
        # 拼成 [2, 77]（正常 + 异常）
        tokenized_prompts = torch.cat((tokenized_prompts_pos, tokenized_prompts_neg), dim = 0)


        # 返回 3 个对象：完整 prompt 嵌入、token id、中间层可学习文本嵌入
        """
        prompt 是一个已经嵌入好的 Token 序列
        token id（PyTorch 张量,可作为索引，去查 Embedding 表,生成的Token Embeddings与 compound_prompts_text 拼接，
        是文本编码器的直接输入；但是在这里是为了提取（整数 ID）来定位。因为 EOT 的 ID 通常是整个序列中最大的
        （或者是特定的结束符 ID））
        """
        return prompts, tokenized_prompts, self.compound_prompts_text