# 导入 torchvision 的 transforms 模块（提供 Resize/CenterCrop/ToTensor/Compose 等）
import torchvision.transforms as transforms
# 原注释：另一条导入路径（已注释掉），把常用变换直接导入当前命名空间，避免每次都写 transforms.xxx
# from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode
# 从 AnomalyCLIP 库导入图像预处理构造函数（本质是 open_clip 的 image_transform 封装）
from AnomalyCLIP_lib.transform import image_transform
# 从 AnomalyCLIP 库导入 CLIP 使用的数据集聚类均值/标准差（用于 Normalize 标准化）
from AnomalyCLIP_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

# 定义通用 min-max 归一化函数：把数值线性映射到 [0,1]（或任意 [min,max] → [0,1]）
def normalize(pred, max_value=None, min_value=None):
    # 若未提供 max/min，则用当前张量/数组自身的极值做归一化（自适应）
    if max_value is None or min_value is None:
        # 减去最小值、除以极差，结果落在 [0,1]
        return (pred - pred.min()) / (pred.max() - pred.min())
    # 若提供了 max/min，则用给定的固定上下界做归一化（可保证跨样本一致）
    else:
        # 减去下界、除以区间长度，结果同样落在 [0,1]（前提是 pred 落在区间内）
        return (pred - min_value) / (max_value - min_value)

# 定义变换工厂：根据命令行参数 args 构造“图像预处理”和“目标（掩码）变换”
def get_transform(args):
    # 用 AnomalyCLIP 的 image_transform 构造图像预处理流水线：
    #   is_train=False 表示推理/评估模式（不含随机增强），mean/std 用 CLIP 官方统计量
    preprocess = image_transform(args.image_size, is_train=False, mean = OPENAI_DATASET_MEAN, std = OPENAI_DATASET_STD)
    # 构造目标（掩码）变换流水线：只做几何变换 + 转张量，不做 Normalize
    target_transform = transforms.Compose([
        # 把掩码强制缩放到 (image_size, image_size)（默认插值，对 PIL 为 BILINEAR）TODO 掩码的 Resize 显式指定NEAREST ，避免边缘模糊
        transforms.Resize((args.image_size, args.image_size)),
        # 再中心裁剪到 image_size（前面已 resize 成正方形，这步实际是 no-op，起“兜底/对齐”作用）
        transforms.CenterCrop(args.image_size),
        # 把 PIL 图/ndarray 转成 [0,1] 的 float 张量，并调整通道维到最前（C,H,W）
        transforms.ToTensor()
    ])
    # 原地替换 preprocess 的第 0 个变换（默认是“保比例短边缩放”）为“直接缩放到固定正方形 + BICUBIC”
    preprocess.transforms[0] = transforms.Resize(size=(args.image_size, args.image_size), interpolation=transforms.InterpolationMode.BICUBIC,
                                                    max_size=None, antialias=None)
    # 原地替换 preprocess 的第 1 个变换（默认 CenterCrop）为图像尺寸的 CenterCrop
    preprocess.transforms[1] = transforms.CenterCrop(size=(args.image_size, args.image_size))
    # 返回图像预处理与目标变换（训练脚本里分别传给 Dataset 的 transform / target_transform）
    return preprocess, target_transform
