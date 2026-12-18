# ========== 导入部分 ==========
# 导入 OpenCV 图像处理库（用于读图、缩放、颜色空间转换、绘制轮廓等）
import cv2
# 导入操作系统模块（用于路径拼接、目录创建）
import os
# 从项目的 transforms 模块导入 normalize 函数（把异常图归一化到 [0,1]）
from utils.transforms import normalize
# 导入 NumPy 数值计算库（用于数组运算）
import numpy as np
# 导入 PyTorch（用于处理 Tensor 类型的输入）
import torch


# ========== 以下是被注释掉的旧版 visualizer ==========
# 旧版 visualizer 接收 pathes（批量的图像路径列表）和 anomaly_map（批量异常图）
# def visualizer(pathes, anomaly_map, img_size, save_path, cls_name):
#     # 遍历每个图像路径
#     for idx, path in enumerate(pathes):
#         # 从路径中取倒数第二段作为类别名（如 bottle）
#         cls = path.split('/')[-2]
#         # 取路径最后一段作为文件名
#         filename = path.split('/')[-1]
#         # 读图 → resize 到 img_size → BGR 转 RGB
#         vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)
#         # 把异常图归一化到 [0,1]
#         mask = normalize(anomaly_map[idx])
#         # 把异常热力图叠加到原图上
#         vis = apply_ad_scoremap(vis, mask)
#         # RGB 转回 BGR（供 cv2.imwrite 保存）
#         vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
#         # 构造保存目录（含类别子目录）
#         save_vis = os.path.join(save_path, 'imgs', cls_name[idx], cls)
#         # 若目录不存在则创建
#         if not os.path.exists(save_vis):
#             os.makedirs(save_vis)
#         # 保存可视化结果
#         cv2.imwrite(os.path.join(save_vis, filename), vis)


# ========== 热力图叠加函数 ==========
# 定义 apply_ad_scoremap：将归一化后的异常分数图（scoremap）以热力图形式叠加到原图上
def apply_ad_scoremap(image, scoremap, alpha=0.5):
    # 将原图RGB转为 float 数组，便于后续加权融合
    np_image = np.asarray(image, dtype=float)
    # 将 scoremap 从 [0,1] 缩放到 [0,255] 并转为 uint8（OpenCV colormap 的输入要求）
    scoremap = (scoremap * 255).astype(np.uint8)
    # 对 scoremap 应用 JET 伪彩色映射（低→蓝，高→红，符合热力图直觉）
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    # 因 JET 输出为 BGR，而原图是 RGB，故转换一次使两者通道一致
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    # 按 alpha 加权融合原图与热力图，并转回 uint8（`alpha` 为原图权重，`1-alpha` 为热力图权重）
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)


# ========== 以下是被注释掉的旧版单图 visualizer ==========
# def visualizer(path, mask, anomaly_map, img_size):
#     # 取文件名（带扩展名）
#     filename = os.path.basename(path)
#     # 取文件所在目录
#     dirname = os.path.dirname(path)
#     # 读图 → resize → BGR 转 RGB
#     vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)
#     # 取异常图第一个通道并归一化
#     mask = normalize(anomaly_map[0])
#     # 叠加异常热力图
#     vis = apply_ad_scoremap(vis, mask)
#     # RGB 转回 BGR 便于保存
#     vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
#     # 在原图同目录下生成新文件名
#     save_vis = os.path.join(dirname, f'anomaly_map_{filename}')
#     # 打印保存路径
#     print(save_vis)
#     # 保存可视化结果
#     cv2.imwrite(save_vis, vis)


# ========== 掩码轮廓绘制函数 ==========
# 定义 draw_mask_contour：在图像上用绿色描边画出 GT 掩码的外轮廓
def draw_mask_contour(image, mask):
    """
    image: numpy H×W×3 (RGB)
    mask: numpy H×W, binary 0/1
    """
    # 将二值 mask 转为 uint8 且值为 0/255（findContours 要求 8 位单通道）
    mask_uint8 = (mask * 255).astype(np.uint8)
    # 提取所有外轮廓（RETR_EXTERNAL 只取外层轮廓，CHAIN_APPROX_SIMPLE 只存关键点）
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 复制一份原图作为输出画布（避免修改输入）
    vis = image.copy()
    # 在输出图上用绿色（RGB 0,255,0）绘制所有轮廓，线宽 2
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)  # 绿色描边
    # 返回画好轮廓的图像
    return vis


# ========== 新版主 visualizer 函数 ==========
# 定义 visualizer：给定原图、GT 掩码、异常图、保存目录等，输出两张对比图
# （一张 GT 轮廓图、一张 MRAD 预测热力图）
def visualizer(img_path, gt_mask, anomaly_map, save_dir, img_size=518, data_dir=None):
    """
    img_path: 原图路径 (str)
    gt_mask: torch.Tensor [1,1,H,W] 或 numpy
    anomaly_map: torch.Tensor [1,H,W] 或 numpy
    save_dir: 保存的文件夹路径
    img_size: 输出图像大小 (默认518)
    """

    # 若保存目录不存在则递归创建（exist_ok=True 表示已存在也不报错）
    os.makedirs(save_dir, exist_ok=True)

    # ---------- 构造输出文件名 ----------
    # 从原路径中切掉 data_dir 前缀，得到相对路径（如 "bottle/test/broken_small/000.png"）
    rel_path = img_path.split(data_dir + '/')[-1]   # e.g. "bottle/test/broken_small/000.png"
    # 把相对路径里的斜杠替换成连字符（扁平化成合法文件名的一部分）
    rel_path = rel_path.replace("/", "-")           # e.g. "bottle-test-broken_small-000.png"
    # 去掉 .png 后缀作为最终文件名基名
    base = rel_path.replace(".png", "")             # e.g. "bottle-test-broken_small-000"

    # ---------- 读取并预处理原图 ----------
    # 用 cv2 读图 → resize 到 img_size×img_size → BGR 转 RGB
    ori = cv2.cvtColor(cv2.resize(cv2.imread(img_path), (img_size, img_size)), cv2.COLOR_BGR2RGB)

    # ---------- GT 掩码可视化 ----------
    # 若 gt_mask 是 torch.Tensor
    if isinstance(gt_mask, torch.Tensor):
        # squeeze 去掉大小为 1 的维度 → 移到 CPU → 转 numpy（避免依赖 CUDA）；[1,1,H,W]→[H,W]
        gt_mask = gt_mask.squeeze().cpu().numpy()
    # 用最近邻插值把掩码缩放到 img_size（最近邻保证二值不被破坏）
    gt_mask = cv2.resize(gt_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    # 在原图上绘制 GT 轮廓（绿色边框）
    gt_vis = draw_mask_contour(ori, gt_mask)
    # 拼出 GT 可视化结果的保存路径
    save_gt = os.path.join(save_dir, f"{base}_gt.png")
    # 保存 GT 可视化（RGB 转 BGR 供 imwrite 使用）
    cv2.imwrite(save_gt, cv2.cvtColor(gt_vis, cv2.COLOR_RGB2BGR))

    # ---------- 异常图可视化 ----------
    # 若 anomaly_map 是 torch.Tensor
    if isinstance(anomaly_map, torch.Tensor):
        # squeeze 去掉大小为 1 的维度 → 移到 CPU → 转 numpy;[1,H,W]→[H,W]
        anomaly_map = anomaly_map.squeeze().cpu().numpy()
    # 若异常图仍是 3 维且第一维为 1（如 [1,H,W]），去掉该维
    if anomaly_map.ndim == 3 and anomaly_map.shape[0] == 1:
        # 取第一个通道，成为 [H,W]
        anomaly_map = anomaly_map[0]
    # 用双线性插值把异常图缩放到 img_size
    anomaly_map = cv2.resize(anomaly_map, (img_size, img_size))
    # 将异常图归一化到 [0,1]（便于 colormap 显示）
    anomaly_map = normalize(anomaly_map)
    # 将归一化后的异常图以 JET 热力图形式叠加到原图上（半透明）
    vis = apply_ad_scoremap(ori, anomaly_map)
    # 拼出 MRAD 异常图可视化结果的保存路径
    save_vis = os.path.join(save_dir, f"{base}_MRAD.png")
    # 保存异常图可视化（RGB 转 BGR 供 imwrite 使用）
    cv2.imwrite(save_vis, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    # 打印两张图的保存路径，便于确认
    print(f"Saved:\n {save_gt}\n {save_vis}")