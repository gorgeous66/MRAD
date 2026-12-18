# 导入 Python 警告模块（用于对未使用的参数发出警告）
import warnings
# 导入 dataclass 及其相关工具：装饰器、转字典方法
from dataclasses import dataclass, asdict
# 导入类型注解相关工具：任意类型、字典、可选、序列、元组、联合类型
from typing import Any, Dict, Optional, Sequence, Tuple, Union

# 导入 PyTorch 深度学习框架
import torch
# 导入 PyTorch 神经网络模块（用于继承 nn.Module 定义自定义变换）
import torch.nn as nn
# 导入 torchvision 函数式变换接口（提供 resize、pad 等函数）
import torchvision.transforms.functional as F

# 从 torchvision.transforms 导入常用变换类：
# Normalize 归一化、Compose 组合、RandomResizedCrop 随机裁剪缩放、
# InterpolationMode 插值模式枚举、ToTensor 张量化、Resize 缩放、CenterCrop 中心裁剪
from torchvision.transforms import Normalize, Compose, RandomResizedCrop, InterpolationMode, ToTensor, Resize, \
    CenterCrop

# 从同包的 constants 模块导入 OpenAI CLIP 数据集的均值与标准差常量
from .constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


# ========== 数据增强配置数据类 ==========
# 使用 dataclass 装饰器定义增强配置类，方便传参和序列化
@dataclass
class AugmentationCfg:
    # 随机缩放裁剪的缩放范围（默认 0.9~1.0，即几乎不缩放）
    scale: Tuple[float, float] = (0.9, 1.0)
    # 随机裁剪的宽高比范围（None 表示不设置）
    ratio: Optional[Tuple[float, float]] = None
    # 颜色抖动参数（单值或三元组，None 表示关闭）
    color_jitter: Optional[Union[float, Tuple[float, float, float]]] = None
    # 插值方式（字符串，None 表示默认）
    interpolation: Optional[str] = None
    # Random Erasing 概率（None 表示关闭）
    re_prob: Optional[float] = None
    # Random Erasing 次数（None 表示关闭）
    re_count: Optional[int] = None
    # 是否使用 timm 库的数据增强管线（默认 False）
    use_timm: bool = False


# ========== ResizeMaxSize 变换类 ==========
# 定义自定义变换：将图像最长边缩放到指定 max_size，不足部分用 fill 颜色填充成正方形
class ResizeMaxSize(nn.Module):

    # 初始化方法
    def __init__(self, max_size, interpolation=InterpolationMode.BICUBIC, fn='max', fill=0):
        # 调用父类 nn.Module 的初始化
        super().__init__()
        # 检查 max_size 是否为整型，不是则抛异常
        if not isinstance(max_size, int):
            raise TypeError(f"Size should be int. Got {type(max_size)}")
        # 保存最大尺寸
        self.max_size = max_size
        # 保存插值模式（默认双三次插值）
        self.interpolation = interpolation
        # 选择缩放函数：fn 为 'min' 时用 min，否则用 min（源码此处逻辑如此，均为 min；见下方说明）
        self.fn = min if fn == 'min' else min
        # 保存填充颜色（默认 0，即黑色）
        self.fill = fill

    # 前向传播：执行实际变换
    def forward(self, img):
        # 若输入是 torch.Tensor
        if isinstance(img, torch.Tensor):
            # 取张量的高、宽（shape[:2]）
            height, width = img.shape[:2]
        # 否则输入是 PIL Image
        else:
            # 取 PIL 图像的宽、高
            width, height = img.size
        # 计算缩放比例：max_size 除以 高宽中的最大值
        scale = self.max_size / float(max(height, width))
        # 若缩放比例不为 1（即需要缩放）
        if scale != 1.0:
            # 计算缩放后的新尺寸（按比例缩放高、宽）
            new_size = tuple(round(dim * scale) for dim in (height, width))
            # 用 torchvision 的函数式 resize 进行插值缩放
            img = F.resize(img, new_size, self.interpolation)
            # 计算高度方向需要填充的总像素
            pad_h = self.max_size - new_size[0]
            # 计算宽度方向需要填充的总像素
            pad_w = self.max_size - new_size[1]
            # 调用函数式 pad 进行填充（左右上下均匀分布），填充值为 fill
            img = F.pad(img, padding=[pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2], fill=self.fill)
        # 返回处理后的图像
        return img


# ========== 辅助函数：转换为 RGB ==========
# 定义将图像转换为 RGB 的辅助函数（处理灰度图或 RGBA 图）
def _convert_to_rgb(image):
    # 调用 PIL 图像的 convert 方法转为 RGB
    return image.convert('RGB')


# ========== 主函数：构建图像变换管线/构建图像数据增强管线 ==========
# 定义 image_transform 函数，根据训练/测试模式构建图像预处理/增强管线
def image_transform(
        # 输入图像的目标尺寸（int 或 tuple）
        image_size: int,
        # 是否为训练模式
        is_train: bool,
        # 归一化均值（None 则使用 OpenAI 数据集默认值）
        mean: Optional[Tuple[float, ...]] = None,
        # 归一化标准差（None 则使用 OpenAI 数据集默认值）
        std: Optional[Tuple[float, ...]] = None,
        # 是否按最长边缩放（True 则用 ResizeMaxSize，False 则用 Resize+CenterCrop）
        resize_longest_max: bool = False,
        # 填充颜色（用于 ResizeMaxSize 的 pad）
        fill_color: int = 0,
        # 增强配置（可以是字典或 AugmentationCfg 对象）
        aug_cfg: Optional[Union[Dict[str, Any], AugmentationCfg]] = None,
):
    # 若未提供 mean，则使用 OpenAI 数据集默认均值
    mean = mean or OPENAI_DATASET_MEAN
    # 若 mean 既不是 list 也不是 tuple（即为单个标量）
    if not isinstance(mean, (list, tuple)):
        # 将其复制为 3 元组（对应 RGB 三通道）
        mean = (mean,) * 3

    # 若未提供 std，则使用 OpenAI 数据集默认标准差
    std = std or OPENAI_DATASET_STD
    # 若 std 既不是 list 也不是 tuple（即为单个标量）
    if not isinstance(std, (list, tuple)):
        # 将其复制为 3 元组（对应 RGB 三通道）
        std = (std,) * 3

    # 若 image_size 是方形的（list/tuple 且高宽相等）
    if isinstance(image_size, (list, tuple)) and image_size[0] == image_size[1]:
        # 则转成单个 int，使 Resize 采用保短边、不失真比例的用法
        image_size = image_size[0]

    # 若 aug_cfg 是字典，则转成 AugmentationCfg 对象
    if isinstance(aug_cfg, dict):
        aug_cfg = AugmentationCfg(**aug_cfg)
    # 否则若为 None，则使用默认的 AugmentationCfg
    else:
        aug_cfg = aug_cfg or AugmentationCfg()
    # 根据 mean/std 构造 Normalize 归一化变换
    normalize = Normalize(mean=mean, std=std)
    # 若处于训练模式
    if is_train:
        # 将 aug_cfg 转成字典，并过滤掉值为 None 的项
        aug_cfg_dict = {k: v for k, v in asdict(aug_cfg).items() if v is not None}
        # 取出并移除 use_timm 项（默认 False）
        use_timm = aug_cfg_dict.pop('use_timm', False)
        # 若使用 timm 增强管线
        if use_timm:
            # 从 timm.data 导入 create_transform（timm 是可选的依赖）
            from timm.data import create_transform  # timm can still be optional
            # 若 image_size 是 tuple/list（非方形）
            if isinstance(image_size, (tuple, list)):
                # 断言至少包含 2 个元素（高、宽）
                assert len(image_size) >= 2
                # 构造输入尺寸：(通道=3, 高, 宽)，取 image_size 最后两位
                input_size = (3,) + image_size[-2:]
            # 否则 image_size 是 int（方形）
            else:
                # 构造输入尺寸：(3, image_size, image_size)
                input_size = (3, image_size, image_size)
            # 默认将插值方式设为 'random'（随机在双三次与双线性间切换，提升鲁棒性）
            aug_cfg_dict.setdefault('interpolation', 'random')
            # 默认关闭颜色抖动
            aug_cfg_dict.setdefault('color_jitter', None)  # disable by default
            # 用 timm 的 create_transform 构造训练变换
            train_transform = create_transform(
                # 输入尺寸
                input_size=input_size,
                # 训练模式
                is_training=True,
                # 水平翻转概率为 0（关闭）
                hflip=0.,
                # 归一化均值
                mean=mean,
                # 归一化标准差
                std=std,
                # Random Erasing 的模式为 'pixel'
                re_mode='pixel',
                # 展开其余增强配置项
                **aug_cfg_dict,
            )
        # 否则不使用 timm，使用 torchvision 组合
        else:
            # 构造由多个变换组成的 Compose 管线
            train_transform = Compose([
                # 随机缩放裁剪：目标尺寸 image_size，缩放范围取配置中的 scale，采用双三次插值
                RandomResizedCrop(
                    image_size,
                    scale=aug_cfg_dict.pop('scale'),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                # 转为 RGB
                _convert_to_rgb,
                # 转为张量
                ToTensor(),
                # 归一化
                normalize,
            ])
            # 若还有未使用的配置项（未消费的键）
            if aug_cfg_dict:
                # 发出警告，提示这些键未使用，需指定 use_timm 才能生效
                warnings.warn(f'Unused augmentation cfg items, specify `use_timm` to use ({list(aug_cfg_dict.keys())}).')
        # 返回训练变换管线
        return train_transform
    # 否则处于评估（测试）模式
    else:
        # 若使用"按最长边缩放并填充"的策略
        if resize_longest_max:
            # 使用自定义 ResizeMaxSize 变换
            transforms = [
                ResizeMaxSize(image_size, fill=fill_color)
            ]
        # 否则采用"先 Resize 再 CenterCrop"的常规策略
        else:
            # 定义常规策略的变换列表
            transforms = [
                # 按短边缩放到 image_size（双三次插值）
                Resize(image_size, interpolation=InterpolationMode.BICUBIC),
                # 中心裁剪到 image_size × image_size
                CenterCrop(image_size),
            ]
        # 在列表末尾追加通用变换：转 RGB、转张量、归一化
        transforms.extend([
            _convert_to_rgb,
            ToTensor(),
            normalize,
        ])
        # 组合所有变换并返回
        return Compose(transforms)