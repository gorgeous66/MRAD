# 导入 hashlib，用于计算下载文件的 SHA256 校验和
import hashlib
# 导入 os，用于路径拼接、目录创建、文件存在性判断
import os
# 导入 urllib，用于从 URL 下载模型权重
import urllib
# 导入 warnings，用于非致命告警（版本过低、校验和不匹配等）
import warnings
# 导入类型标注工具：Union（联合类型）与 List（列表类型）
from typing import Union, List
# 导入 pkg_resources 的 packaging，用于解析和比较版本号字符串
from pkg_resources import packaging

# 导入 PyTorch 主库
import torch
# 导入 PIL 的 Image，用于图像读取（本文件仅在类型语义上使用）
from PIL import Image
# 导入 torchvision 的组合变换与基础变换（Compose/Resize/ToTensor/Normalize）
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
# 导入 tqdm，用于下载进度条
from tqdm import tqdm
# 导入 numpy（本文件中实际未直接使用，属于残留导入）
import numpy as np

# from .lora import（LoRA 相关导入被注释掉，说明该分支未启用）
# 从同包的 build_model 模块导入模型构建函数（根据 name 与 state_dict 组装 AnomalyCLIP 主干）
from .build_model import build_model
# 从同包导入简易分词器，并把类重命名为 _Tokenizer（下划线前缀表示内部使用）
from .simple_tokenizer import SimpleTokenizer as _Tokenizer
# 导入插值模式枚举，用于指定 Resize 的插值算法（BICUBIC 双三次）
from torchvision.transforms import InterpolationMode

# 若 PyTorch 版本低于 1.7.1，则发出告警（提示可能存在兼容性问题）
if packaging.version.parse(torch.__version__) < packaging.version.parse("1.7.1"):
    # 打印版本过低告警
    warnings.warn("PyTorch version 1.7.1 or higher is recommended")


# 定义本模块对外导出的符号列表（`from module import *` 时生效）
__all__ = ["available_models", "load", 
           "get_similarity_map",  "compute_similarity"]
# 实例化一个全局分词器对象，供后续文本编码使用
_tokenizer = _Tokenizer()

# 定义可用模型名 → 预训练权重下载 URL 的映射表
_MODELS = {
    # ViT-L/14@336px：URL 倒数第二段即该权重的 SHA256 前缀，用于下载后校验
    "ViT-L/14@336px": "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
}


# 定义下载函数：给定 URL 与缓存目录，返回本地权重文件路径（已存在则直接复用）
def _download(
        url: str,
        cache_dir: Union[str, None] = None,
):

    # 若调用方未指定缓存目录
    if not cache_dir:
        # 原注释的三条候选路径（前两条为历史遗留，已注释）
        # cache_dir = os.path.expanduser("~/.cache/clip")
        # cache_dir = os.path.expanduser("/root/data/xcr3/projects/AnomalyCLIP-main/checkpoint")
        # 实际使用：硬编码到作者本机的 checkpoints 目录（可移植性差）
        cache_dir = os.path.expanduser("/home/chen/research/projects/MRAD/checkpoints")
    # 递归创建缓存目录，已存在则忽略（exist_ok=True 避免竞态报错）
    os.makedirs(cache_dir, exist_ok=True)
    # 从 URL 中取出文件名（如 ViT-L-14-336px.pt）
    filename = os.path.basename(url)

    # 若 URL 来自 OpenAI 官方存储
    if 'openaipublic' in url:
        # 则取倒数第二段作为期望的 SHA256（OpenAI 的 URL 约定）
        expected_sha256 = url.split("/")[-2]
    # 若 URL 来自 mlfoundations（open_clip 的 HuggingFace 镜像）
    elif 'mlfoundations' in url:
        # 则从文件名中去掉扩展名、再按 '-' 切分取最后一段作为 SHA256 前缀
        expected_sha256 = os.path.splitext(filename)[0].split("-")[-1]
    # 其它来源
    else:
        # 无法得知期望校验和，置为空字符串（表示跳过校验）
        expected_sha256 = ''

    # 拼出本地目标文件完整路径
    download_target = os.path.join(cache_dir, filename)

    # 若该路径存在但不是普通文件（如是个目录）
    if os.path.exists(download_target) and not os.path.isfile(download_target):
        # 抛出运行时错误，避免后续读写出错
        raise RuntimeError(f"{download_target} exists and is not a regular file")

    # 若目标文件已存在（是普通文件）
    if os.path.isfile(download_target):
        # 若有期望校验和
        if expected_sha256:
            # 读取整个文件计算 SHA256，并判断是否以期望值开头
            if hashlib.sha256(open(download_target, "rb").read()).hexdigest().startswith(expected_sha256):
                # 校验通过，直接返回已有文件路径
                return download_target
            # 校验不通过
            else:
                # 告警：文件存在但校验和不匹配，将重新下载
                warnings.warn(f"{download_target} exists, but the SHA256 checksum does not match; re-downloading the file")
        # 若无期望校验和
        else:
            # 直接信任已有文件并返回
            return download_target

    # 打开远程 URL 作为输入流，同时以二进制写模式打开本地文件作为输出流
    with urllib.request.urlopen(url) as source, open(download_target, "wb") as output:
        # 构造 tqdm 进度条：总长度取响应头 Content-Length，单位为字节并自动缩放（KB/MB）
        with tqdm(total=int(source.headers.get("Content-Length")), ncols=80, unit='iB', unit_scale=True) as loop:
            # 循环分块读取
            while True:
                # 每次读 8192 字节
                buffer = source.read(8192)
                # 读到空即表示传输结束
                if not buffer:
                    # 跳出循环
                    break

                # 把该块写入本地文件
                output.write(buffer)
                # 进度条前进相应字节数
                loop.update(len(buffer))

    # 下载完成后，若有期望校验和但实际不匹配
    if expected_sha256 and not hashlib.sha256(open(download_target, "rb").read()).hexdigest().startswith(expected_sha256):
        # 抛出运行时错误，防止使用被篡改/损坏的权重
        raise RuntimeError(f"Model has been downloaded but the SHA256 checksum does not not match")

    # 返回下载完成的本地文件路径
    return download_target


# 定义辅助变换：把任意模式的 PIL 图统一转成 RGB 三通道
def _convert_image_to_rgb(image):
    # 调用 PIL 的 convert 方法
    return image.convert("RGB")


# 定义 CLIP 官方预处理流水线（n_px 为目标分辨率）
def _transform(n_px):
    # 返回一个 Compose 组合变换
    return Compose([
        # 直接拉伸到 (n_px, n_px)，使用双三次插值（注意：不保宽高比）
        Resize((n_px, n_px), interpolation=InterpolationMode.BICUBIC),
        # CenterCrop(n_px), # rm center crop to explain whole image
        # 即：为了"解释整张图"（不丢边缘），故意移除了中心裁剪
        # 把图像转为 RGB 三通道
        _convert_image_to_rgb,
        # 把 PIL 图转成 [0,1] 的 float 张量，形状 (3, H, W)
        ToTensor(),
        # 用 CLIP 官方统计量做标准化，输出约 [-2,2] 的实数张量
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


# 定义"列出可用模型名"的函数
def available_models() -> List[str]:
    # 文档字符串：返回可用 CLIP 模型名列表
    """Returns the names of available CLIP models"""
    # 返回字典的键列表
    return list(_MODELS.keys())


# 定义加载 state_dict 的工具函数（处理多种保存格式与 DataParallel 前缀）
def load_state_dict(checkpoint_path: str, map_location='cpu'):
    # 用 torch.load 读入检查点，可指定映射设备
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    # 若检查点本身是 dict 且包含 'state_dict' 键（常见于 Lightning / 自定义训练脚本保存格式）
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        # 取出真正的权重字典
        state_dict = checkpoint['state_dict']
    # 否则
    else:
        # 认为检查点本身就是权重字典
        state_dict = checkpoint
    # 若第一个 key 以 'module' 开头（说明是多卡 DataParallel 保存的）
    if next(iter(state_dict.items()))[0].startswith('module'):
        # 去掉所有 key 的前 7 个字符（'module.'）以还原为单卡格式
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    # 返回规整后的权重字典
    return state_dict

# 定义把权重加载进模型的工具函数
def load_checkpoint(model, checkpoint_path, strict=True):
    # 先调用上面的工具取得规整后的 state_dict
    state_dict = load_state_dict(checkpoint_path)
    # 注释原文：detect old format and make compatible with new format
    # 若权重里有旧格式的 'positional_embedding' 且模型本身没有该属性
    if 'positional_embedding' in state_dict and not hasattr(model, 'positional_embedding'):
        # 则调用转换函数（⚠️ 该函数本文件未导入/未定义，一旦触发会 NameError）
        state_dict = convert_to_custom_text_state_dict(state_dict)
    # 调整位置编码的形状以适配当前模型的分辨率（⚠️ 同样未定义）
    resize_pos_embed(state_dict, model)
    # 把权重加载进模型，返回不兼容键信息
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    # 返回不兼容键信息，便于调用方检查
    return incompatible_keys

# 定义主加载函数：给定模型名或本地路径，返回 (模型, 预处理)
def load(name: str, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", design_details = None, jit: bool = False, download_root: str = None):
    # 文档字符串：说明各参数与返回值含义（原文保留）
    """Load a CLIP model

    Parameters
    ----------
    name : str
        A model name listed by `clip.available_models()`, or the path to a model checkpoint containing the state_dict

    device : Union[str, torch.device]
        The device to put the loaded model

    jit : bool
        Whether to load the optimized JIT model or more hackable non-JIT model (default).

    download_root: str
        path to download the model files; by default, it uses "~/.cache/clip"

    Returns
    -------
    model : torch.nn.Module
        The CLIP model

    preprocess : Callable[[PIL.Image], torch.Tensor]
        A torchvision transform that converts a PIL image into a tensor that the returned model can take as its input
    """
    # 打印模型名，便于日志排查
    print("name", name)
    # 若传入的是已知模型名（在 _MODELS 中）
    if name in _MODELS:
        # 原注释的两条历史路径（已注释）
        # model_path = _download(_MODELS[name], download_root or os.path.expanduser("~/.cache/clip"))
        # model_path = _download(_MODELS[name], download_root or os.path.expanduser("/root/data/xcr3/projects/AnomalyCLIP-main/checkpoint"))
        # TODO 调用下载函数获取本地权重路径（默认缓存到硬编码目录）
        model_path = _download(_MODELS[name], download_root or os.path.expanduser("/home/chen/research/projects/MRAD/checkpoints"))
    # 若传入的是一个本地文件路径
    elif os.path.isfile(name):
        # 直接当作权重路径使用
        model_path = name
    # 既不是已知名也不是有效文件
    else:
        # 抛出运行时错误并提示可用模型
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    # 以二进制只读方式打开权重文件
    with open(model_path, 'rb') as opened_file:
        # 尝试按 JIT 归档格式加载
        try:
            # loading JIT archive
            # JIT 加载；jit=True 时直接映射到目标设备，否则先放 CPU；并设为 eval 模式
            model = torch.jit.load(opened_file, map_location=device if jit else "cpu").eval()
            # JIT 模型自带结构，无需额外 state_dict
            state_dict = None
        # 若失败（说明不是 JIT 归档，而是普通 state_dict）
        except RuntimeError:
            # loading saved state dict
            # 若调用方要求 jit
            if jit:
                # 告警：该文件不是 JIT 归档，将按 state_dict 加载
                warnings.warn(f"File {model_path} is not a JIT archive. Loading as a state dict instead")
                # 把 jit 标志降级为 False
                jit = False
            # 用 torch.load 读取权重字典（先加载到 CPU）
            state_dict = torch.load(opened_file, map_location="cpu")

    # 若不走 JIT 分支（常规路径）
    if not jit:
        # 用 build_model 根据模型名、权重与 design_details（AnomalyCLIP 的 DAPM 配置）构建模型，并移到设备
        model = build_model(name, state_dict or model.state_dict(), design_details).to(device)
        # 若目标是 CPU
        if str(device) == "cpu":
            # 强制转 float32（JIT 权重可能是 float16）
            model.float()
        # 返回模型与按模型输入分辨率构造的预处理
        return model, _transform(model.visual.input_resolution)

    # 以下为 JIT 模型的设备补丁逻辑（patch the device names）
    # 用 torch.jit.trace 构造一个只含目标设备常量的图，作为"设备节点"模板,造一个“只能在 device 上产出张量”的迷你脚本，把设备信息固化成图里的常量。
    device_holder = torch.jit.trace(lambda: torch.ones([]).to(torch.device(device)), example_inputs=[])
    # 在该图中找出所有 prim::Constant 节点，筛出含 "Device" 的，取最后一个作为设备常量节点
    device_node = [n for n in device_holder.graph.findAllNodes("prim::Constant") if "Device" in repr(n)][-1]

    # 定义给模块打设备补丁的函数
    def patch_device(module):
        # 尝试取模块的计算图（非 script 模块没有 graph 属性）
        try:
            # 有 graph 则包成列表，否则空列表, hasattr判断对象是否拥有某个属性
            graphs = [module.graph] if hasattr(module, "graph") else []
        # 访问 graph 可能抛 RuntimeError
        except RuntimeError:
            # 出错则视为无图
            graphs = []

        # 若模块有 forward1 方法（CLIP 的 encode_image 等有多个前向）
        if hasattr(module, "forward1"):
            # 把 forward1 的图也加入待处理列表
            graphs.append(module.forward1.graph)

        # 遍历所有图
        for graph in graphs:
            # 遍历图中所有常量节点
            for node in graph.findAllNodes("prim::Constant"):
                # 若节点有 value 属性且值以 "cuda" 开头（说明是硬编码的 GPU 设备）
                if "value" in node.attributeNames() and str(node["value"]).startswith("cuda"):
                    # 用模板设备节点覆盖它，从而把设备改成目标设备
                    node.copyAttributes(device_node)

    # 对模型所有子模块应用设备补丁
    model.apply(patch_device)
    # 对 encode_image 单独应用（它是独立 ScriptMethod）,对 CLIP 的图像编码分支打补丁
    patch_device(model.encode_image)
    # 对 encode_text 单独应用,对 CLIP 的文本编码分支打补丁
    patch_device(model.encode_text)

    # patch dtype to float32 on CPU
    # 若目标设备是 CPU
    if str(device) == "cpu":
        # 构造一个 float 常量节点作为模板
        float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
        # 找到该图中 aten::to 节点的第 2 个输入（即 dtype 参数）
        float_input = list(float_holder.graph.findNode("aten::to").inputs())[1]
        # 取得该输入对应的节点（float 常量节点）
        float_node = float_input.node()

        # 定义给模块打 float 类型补丁的函数
        def patch_float(module):
            # 同样尝试获取图列表
            try:
                # 有 graph 则包成列表，否则空
                graphs = [module.graph] if hasattr(module, "graph") else []
            # 访问 graph 可能出错
            except RuntimeError:
                # 出错则视为无图
                graphs = []

            # 若有 forward1，也加入其图
            if hasattr(module, "forward1"):
                # 追加 forward1 的计算图
                graphs.append(module.forward1.graph)

            # 遍历所有图
            for graph in graphs:
                # 找出所有 aten::to 节点（类型转换）
                for node in graph.findAllNodes("aten::to"):
                    # 取出该节点的所有输入
                    inputs = list(node.inputs())
                    # dtype 可能是第 2 或第 3 个参数（位置不固定）
                    for i in [1, 2]:  # dtype can be the second or third argument to aten::to()
                        # 若该输入的常量值为 5（对应 torch.float16 的枚举值）
                        if inputs[i].node()["value"] == 5:
                            # 用 float32 常量节点覆盖它
                            inputs[i].node().copyAttributes(float_node)

        # 对模型所有子模块应用类型补丁
        model.apply(patch_float)
        # 对 encode_image 应用
        patch_float(model.encode_image)
        # 对 encode_text 应用
        patch_float(model.encode_text)

        # 再整体转成 float32 兜底
        model.float()

    # 返回 JIT 模型与按 input_resolution 构造的预处理
    return model, _transform(model.input_resolution.item())


# 定义把 patch 级相似度还原成二维相似度图并上采样的函数
def get_similarity_map(sm, shape):
    # 由 token 数开平方推断特征图边长（如 1369 → 37）
    side = int(sm.shape[1] ** 0.5)
    # 把 (B, N, C) reshape 成 (B, side, side, C) 再 permute 成 (B, C, side, side);C=2 [正常,异常]
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)
    # 双线性插值上采样到 (shape, shape) 的目标分辨率
    sm = torch.nn.functional.interpolate(sm, shape, mode='bilinear')
    # 再 permute 回 (B, H, W, C)，方便调用方按通道索引
    sm = sm.permute(0, 2, 3, 1)
    # 返回相似度图
    return sm


# 定义计算图文相似度并归一化为概率的函数
def compute_similarity(image_features, text_features, sign =False):#cr_modify
    # 若 sign=True（另一种相似度计算分支）
    if sign:
        # 取第一个图像 token 与所有文本特征做矩阵乘（⚠️ 该结果未被使用，属残留代码）
        prob_1 = image_features[:, :1, :] @ text_features.t()
        # 解包维度：b=批大小，n_t=文本 prompt 数，n_i=图像 token 数，c=特征维度
        b, n_t, n_i, c = image_features.shape[0], text_features.shape[0], image_features.shape[1], image_features.shape[2]
        # 把图像特征 reshape 成 (b, n_i, 1, c)，文本特征 reshape 成 (1, 1, n_t, c)，利用广播
        feats = image_features.reshape(b, n_i, 1, c) * text_features.reshape(1, 1, n_t, c)
        # 在最后一维求和，等价于逐 token 的点积，得到 (b, n_i, n_t)
        similarity = feats.sum(-1)
    # 默认分支（实际被训练脚本使用）
    else:
        # 直接批量矩阵乘：(B, N_i, C) @ (B, C,
        #  N_t) → (B, N_i, N_t)
        # torch.matmul 永远只把最后两维当作真正的矩阵进行乘法，前面的维度全部视为批次维度进行广播
        similarity = torch.matmul(image_features, text_features.transpose(1, 2))  # [8, 1370, 2]
#     b, n_i, c = image_features.shape
#     b_t, n_t, c_t = text_features.shape
# （以下为注释掉的"显式归一化 + bmm"等价实现，说明作者曾考虑手动归一化）
#     # 2. 归一化特征
#     image_features = image_features / image_features.norm(dim=-1, keepdim=True)  # [b, n_i, c]
#     text_features = text_features / text_features.norm(dim=-1, keepdim=True)  # [b, n_t, c]

#     # 3. 计算余弦相似度
#     similarity = torch.bmm(image_features, text_features.transpose(1, 2))  # [b, n_i, c] @ [b, c, n_t] -> [b, n_i, n_t]

#   # [b, n_i, n_t]
    # 除以温度 0.07 做锐化，再在"文本 prompt"维度（最后一维，2 类：正常/异常）做 softmax 归一化为概率
    return (similarity/0.07).softmax(-1)
