# 导入自定义的 AnomalyCLIP 核心库（包含模型加载、相似度计算、DAPM 等）
import AnomalyCLIP_lib
# 导入 PyTorch 深度学习框架
import torch
# 导入命令行参数解析模块
import argparse
# 导入 PyTorch 函数式接口（用于归一化、插值等操作）
import torch.nn.functional as F
# 导入 AnomalyCLIP 的可学习提示学习器
from models.prompt_learner import AnomalyCLIP_PromptLearner
# 导入损失函数：FocalLoss 和 BinaryDiceLoss（本文件未直接使用）
from utils.loss import FocalLoss, BinaryDiceLoss
# 导入图像预处理变换与归一化函数
from utils.transforms import normalize, get_transform
# 导入自定义数据集类
from utils.dataset import Dataset
# 导入日志记录器
from utils.logger import get_logger
# 导入进度条工具
from tqdm import tqdm
# 导入 MLP 相关模块：AnomalyMLP、MLP、Projector、平均邻域平滑函数
from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
# 导入注意力模块：正常特征注意力和交叉注意力池化
from models.attention import NormalFeatureAttention, CrossAttentionPooling
# 导入操作系统相关功能（路径拼接等）
import os
# 导入时间模块（用于计时）
import time
# 导入随机数模块
import random
# 导入 NumPy 数值计算库
import numpy as np
# 导入表格美化打印工具
from tabulate import tabulate
# 导入 MRAD 核心功能：构建缓存、计算得分、计算 patch 得分、构建 patch 缓存等
from mrad import build_cache_model, compute_socre, compute_patch_socre, build_patch_cache_model, similarity_experiment
# 导入可视化工具
from utils.visualization import visualizer
# 导入图像级和像素级评价指标计算函数
from utils.metrics import image_level_metrics, pixel_level_metrics
# 导入高斯滤波器（用于对异常图平滑去噪）
from scipy.ndimage import gaussian_filter


# ========== 随机种子设置函数 ==========
# 定义设置随机种子的函数，保证实验可复现
def setup_seed(seed):
    # 设置 PyTorch 的 CPU 随机种子
    torch.manual_seed(seed)
    # 设置 PyTorch 的 GPU 随机种子
    torch.cuda.manual_seed_all(seed)
    # 设置 NumPy 随机种子
    np.random.seed(seed)
    # 设置 Python 内置随机种子
    random.seed(seed)
    # 强制 cuDNN 使用确定性算法，保证结果可复现
    torch.backends.cudnn.deterministic = True
    # 关闭 cuDNN 的自动算法选择（关闭 benchmark 模式）
    torch.backends.cudnn.benchmark = False


# ========== 主测试函数 ==========
# 定义测试主函数，接收命令行参数
def test(args):
    # 获取图像尺寸（默认 518）
    img_size = args.image_size
    # 获取使用的特征层列表（默认 [6, 12, 18, 24]）
    features_list = args.features_list
    # 获取数据集路径
    dataset_dir = args.data_path
    # 获取结果保存路径
    save_path = args.save_path
    # 获取数据集名称
    dataset_name = args.dataset
    # 获取融合权重系数 k（用于图像级与像素级分数融合）
    k = args.k
    # 若数据集是 mvtec，则缓存加载 visa 的，分割类别为 mvtec（跨数据集评测设置）
    if dataset_name == 'mvtec':
        # 分割评估类别设置为 mvtec
        seg_classi = 'mvtec'
        # 缓存模型使用 visa 的缓存
        cache_name = 'visa'
    # 若数据集是 visa，则缓存加载 mvtec 的
    elif dataset_name == 'visa':
        # 缓存使用 mvtec
        cache_name = 'mvtec'
        # 分割类别为 visa
        seg_classi = 'visa'
    # 其他情况（默认）
    else:
        # 缓存使用 visa
        cache_name = 'visa'
        # 分割类别为 mvtec
        seg_classi = 'mvtec'

    # 初始化日志记录器，写入到保存路径
    logger = get_logger(args.save_path)
    # 获取计算设备（默认 cuda:0）
    device = args.device

    # 构造 AnomalyCLIP 参数字典：提示长度12、可学习文本嵌入深度9与单层可学习的长度4
    AnomalyCLIP_parameters = {"Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth, "learnabel_text_embedding_length": args.t_n_ctx}
    
    # 加载 AnomalyCLIP 主模型（ViT-L/14@336px 骨架）并传入参数
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters)
    # 将模型切换为评估模式（关闭 dropout/BN 更新）
    model.eval()
  

    # 获取图像预处理与目标（掩码）变换
    preprocess, target_transform = get_transform(args)
    # 构建测试数据集对象
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.dataset)
    # 构建测试数据加载器，batch_size=1 逐张加载，不打乱顺序
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    # 以下两行被注释：用于从测试集自建缓存（visa）
    # cache_key, cache_value = build_cache_model(load_cache=False, clip_model=model, train_loader_cache=test_dataloader, device=device,dir='...')
    # 以下两行被注释：用于从 mvtec 数据集自建缓存
    # mvtec_data = Dataset(...)
    # mvtec_dataloader = torch.utils.data.DataLoader(...)
    # cache_key, cache_value = build_cache_model(load_cache=False, clip_model=model, train_loader_cache=mvtec_dataloader, device=device,dir='...')

    # 获取数据集中所有物体类别的名称列表
    obj_list = test_data.obj_list

    # 初始化结果字典，用于存储每个类别的评估数据
    results = {}
    # 初始化指标字典
    metrics = {}
    # 遍历每个物体类别
    for obj in obj_list:
        # 初始化当前物体的结果字典
        results[obj] = {}
        # 初始化图像级 真实值（GT） 标签列表
        results[obj]['gt_sp'] = []
        # 初始化图像级预测分数列表
        results[obj]['pr_sp'] = []
        # 初始化 GT 掩码列表（像素级）
        results[obj]['imgs_masks'] = []
        # 初始化异常图列表（像素级）
        results[obj]['anomaly_maps'] = []
        # 初始化当前物体的指标字典
        metrics[obj] = {}
        # 初始化像素级 AUROC 指标
        metrics[obj]['pixel-auroc'] = 0
        # 初始化像素级 AUPRO 指标
        metrics[obj]['pixel-aupro'] = 0
        # 初始化像素级 AP 指标
        metrics[obj]['pixel-ap'] = 0
        # 初始化图像级 AUROC 指标
        metrics[obj]['image-auroc'] = 0
        # 初始化图像级 AP 指标
        metrics[obj]['image-ap'] = 0

    # 构建可学习提示学习器（先在 CPU 上构建）
    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
    # 构建图像级投影 MLP
    image_proj = MLP()
    # 构建 patch 级投影器（输入 1024 维，输出 768 维，length=2）
    patch_proj = Projector(1024, 768, length=2)
    # 构建提示投影 MLP（用于将 patch 特征转为提示 bias），
    prompt_proj = AnomalyMLP()
    # 构建交叉注意力池化模块（本文件未直接使用）
    normal_atten = CrossAttentionPooling()

    # 获取模型类型（mrad-clip / mrad-ft / mrad-tf）
    model_type = args.model_type

    # 仅 mrad-clip 与 mrad-ft 需要加载投影权重
    if model_type in ['mrad-clip', 'mrad-ft']:
        # 从 checkpoint 加载权重字典
        checkpoint = torch.load(args.checkpoint_path)
        # 加载 image_proj 权重
        image_proj.load_state_dict(checkpoint["image_proj"])
        # 将 image_proj 移至目标设备
        image_proj.to(device)
        # 加载 patch_proj 权重
        patch_proj.load_state_dict(checkpoint["patch_proj"])
        # 将 patch_proj 移至目标设备
        patch_proj.to(device)

    # 仅 mrad-clip 需要加载 prompt_learner 与 prompt_proj
    if model_type == 'mrad-clip':
        # 加载 prompt_learner 权重
        prompt_learner.load_state_dict(checkpoint["prompt_learner"])
        # 将 prompt_learner 移至目标设备
        prompt_learner.to(device)
        # 加载 prompt_proj 权重
        prompt_proj.load_state_dict(checkpoint["prompt_proj"])
        # 将 prompt_proj 移至目标设备
        prompt_proj.to(device)

    # 将主干模型移至目标设备
    model.to(device)
    # 替换第 24 层的 DAPM 模块（用于特征对齐）
    model.visual.DAPM_replace(DPAM_layer=24)

    # 加载图像级缓存（键为归一化图像特征，值为对应标签）
    cache_key, cache_value = build_cache_model(load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=os.path.join(args.cache_dir, f'cache_model_{cache_name}.pt'))
    # 加载 patch 级缓存（键为 patch 特征，值为 patch 标签）
    cache_keys_patch, cache_values_patch = build_patch_cache_model(load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=os.path.join(args.cache_dir, f'cache_patch_model_{cache_name}.pt'))
    # 打印图像级缓存键的形状
    print(f"cache_key:{cache_key.shape}")
    # 打印 patch 级缓存键的形状
    print(f"cache_keys_patch:{cache_keys_patch.shape}")


    # 记录测试开始时间
    start = time.time()
    # 统计正常样本数与异常样本数
    norm_num, anom_num = 0, 0
    # 遍历测试数据加载器
    for idx, items in enumerate(tqdm(test_dataloader)):
        # 获取图像张量并移至设备
        image = items['img'].to(device)
        # 获取类别名称
        cls_name = items['cls_name']
        # 获取类别 ID
        cls_id = items['cls_id']
        # 获取 GT 掩码
        gt_mask = items['img_mask']
        # 将 GT 掩码二值化（>0.5 为 1，否则为 0）
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        # 将 GT 掩码追加到对应类别的结果中
        results[cls_name[0]]['imgs_masks'].append(gt_mask)  # px
        # 将图像级 GT 标签追加到结果中
        results[cls_name[0]]['gt_sp'].extend(items['anomaly'].detach().cpu())

        # 若当前样本为正常，正常计数 +1
        if items['anomaly'] == 0:
            norm_num += 1
        # 否则异常计数 +1
        else:
            anom_num += 1

        # 在无梯度模式下进行推理
        with torch.no_grad():
            # 编码图像:获取图像特征、patch 特征、CLS token、各层 patch 投影
            image_features, patch_features, all_cls_tokens, patch_projections = model.encode_image(image, features_list, DPAM_layer=24)

            # 取第 4 层（索引 3）的 patch 投影特征
            patch_pojection = patch_projections[3]
            # 对 patch 投影特征进行邻域平均平滑
            patch_pojection = average_neighbor(patch_pojection)
            # 对投影特征做 L2 归一化
            patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)
            # 取第 4 层的 patch 特征
            patch_f_bia = patch_features[3]
            # 对 patch 特征做邻域平均平滑
            patch_f_bia = average_neighbor(patch_f_bia)
            # 对 patch 特征做 L2 归一化
            patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)

            # 判断是否需要使用投影（mrad-tf 不使用投影）
            use_proj = (model_type != 'mrad-tf')

            # 计算像素级（patch 级）异常分割 logit，
            # 返回 seg_logit（注意力）、patch_f_bia（patch特征（正常、异常））、ori_weight、ft_weight
            seg_logit, patch_f_bia, ori_weight, ft_weight = compute_patch_socre(
                patch_f_bia, cache_keys_patch, cache_values_patch,
                device=device,
                proj=patch_proj if use_proj else None,
                need_mask=False,
                patch_projection=patch_pojection,
                gt_mask=items['img_mask'],
                is_mradft=(model_type != 'mrad-clip'),
                use_proj=use_proj
            )
            # 将 seg_logit 上采样为与原图尺寸一致的相似度图
            seg_similarity_map = AnomalyCLIP_lib.get_similarity_map(seg_logit, args.image_size)

            # 仅 mrad-clip 需要 CLIP 图文对齐分支
            if model_type == 'mrad-clip':
                # 用 prompt_proj 将 patch_f_bia 的两个通道映射为 bias
                bias = prompt_proj(patch_f_bia[:, 0, :], patch_f_bia[:, 1, :])
                # 用 prompt_learner 生成可学习文本提示（bias 参与生成）
                prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
                # 对可学习文本提示编码为文本特征
                text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
                # 对文本特征做 L2 归一化
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # 对图像级特征做 L2 归一化
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            # 计算图像级缓存匹配 logit（同时返回可能未使用的第二项）
            cache_logits, _ = compute_socre(
                image_features, cache_key, cache_value, device,
                proj=image_proj if use_proj else None,
                use_proj=use_proj
            )

            # 将缓存 logit 作为图像级预测分数
            text_probs = cache_logits
            # 取第 1 类（异常类）的概率作为图像级分数(全局分类分数)
            text_probs = text_probs[:, 1]
            # 初始化异常图列表
            anomaly_map_list = []

            # 遍历各层 patch 投影
            for idx, patch_feature in enumerate(patch_projections):
                # 仅处理层索引 ≥ feature_map_layer[3] 的层（即最后一层）
                if idx >= args.feature_map_layer[3]:
                    # 对 patch 特征做邻域平均平滑
                    patch_feature = average_neighbor(patch_feature)
                    # 对平滑后特征做 L2 归一化
                    patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

                    # mrad-clip：使用 CLIP 图文对齐生成异常图
                    if model_type == 'mrad-clip':
                        # 计算 patch 特征与文本特征的相似度
                        similarity = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features)
                        # 将相似度上采样为原图尺寸
                        similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size)
                        # 由"异常相似度 + 1 - 正常相似度"计算异常图
                        """
                        通道 1直接告诉你：“这里有多像异常”。
                        通道 0 反转（1-s[...,0]）间接告诉你：“这里有多不像正常”。
                        平衡偏差：有时候模型可能因为某些纹理特殊，既不像正常，也不像典型的异常。通过取平均，
                        可以平衡“异常特征”和“非正常特征”的权重，避免单一分数图的偏差，使最终的异常区域更加平滑和准确。
                        """
                        anomaly_map1 = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                        # 将异常图追加到列表
                        anomaly_map_list.append(anomaly_map1)
                    # mrad-ft 与 mrad-tf：使用 seg 相似度图
                    else:
                        # 直接取 seg 相似度图的第 1 类（异常类）作为异常图
                        anomaly_map2 = seg_similarity_map[..., 1]
                        # 将异常图追加到列表
                        anomaly_map_list.append(anomaly_map2)

            # 将多层异常图堆叠为张量，形状 [层数, H, W]
            anomaly_map = torch.stack(anomaly_map_list)  # [1 518 518]
            # 对每个异常图做高斯滤波（sigma=args.sigma）进行平滑去噪
            # .detach()切断计算图，脱离梯度追踪
            anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in anomaly_map.detach().cpu()], dim=0)
            
            # 沿层维度求和，融合为一张异常图
            anomaly_map = anomaly_map.sum(dim=0)
            # 将异常图展平为一维向量
            map_flat = anomaly_map.flatten()
            # 取异常图中 top 1% 的高值；int(... * 0.01)取前 1% 的元素个数k；torch.topk返回最大的 k 个值及其索引；_是索引，这里不需要
            topk_values, _ = torch.topk(map_flat, int(map_flat.shape[0] * 0.01))
            # 计算 top 1% 的均值
            topk_mean = topk_values.mean()
            # 融合图像级分数与像素级 top-1% （局部异常分数）均值作为最终图像级分数；公式9
            text_probs = (1 - k) * topk_mean + k * text_probs
            # 将当前图像的预测分数追加到结果中
            results[cls_name[0]]['pr_sp'].extend(text_probs.detach().cpu())
            # 将当前图像的异常图追加到结果中
            results[cls_name[0]]['anomaly_maps'].append(anomaly_map)
        # 若开启了可视化，则调用可视化函数保存可视化图像
        if args.visulize_bool:
            # 可视化当前图像及其 GT 掩码与异常图
            visualizer(items['img_path'][0], gt_mask, anomaly_map.detach().cpu().numpy(), save_dir=os.path.join(args.save_path, 'visualization', dataset_name), img_size=args.image_size, data_dir=dataset_dir)
    # 记录测试结束时间
    end = time.time()
    # 打印测试耗时
    print(f"time cost:{end - start}")
    # 初始化表格行列表
    table_ls = []
    # 初始化图像级 AUROC 列表
    image_auroc_list = []
    # 初始化图像级 AP 列表
    image_ap_list = []
    # 初始化像素级 AUROC 列表
    pixel_auroc_list = []
    # 读取是否计算像素级 AUPRO 的标志
    compute_pixel_aupro = args.compute_pixel_aupro
    # 若需要计算 AUPRO 则初始化列表，否则置 None
    pixel_aupro_list = [] if compute_pixel_aupro else None
    # 初始化像素级 F1 列表（本文件未使用）
    pixel_f1_list = []
    # 遍历每个物体类别的评估结果
    for obj in tqdm(obj_list):
        # 初始化当前物体的表格行
        table = []
        # 将物体名称加入表格行
        table.append(obj)
        # 将该物体所有 GT 掩码拼接成一个大张量
        """
        因为后续的指标计算（如像素级 AUROC）需要一次性拿到该类别所有样本的 GT 和预测分数，
        才能把 N 张图的所有像素点汇总成一个大样本集来算 ROC 曲线
        """
        results[obj]['imgs_masks'] = torch.cat(results[obj]['imgs_masks'])
        # 将该物体所有异常图拼接并转为 numpy
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu().numpy()
        # 若评估模式为图像级
        if args.metrics == 'image-level':
            # 计算图像级 AUROC
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            # 计算图像级 AP
            image_ap = image_level_metrics(results, obj, "image-ap")
            # 将 AUROC 添加到表格行
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            # 将 AP 添加到表格行
            table.append(str(np.round(image_ap * 100, decimals=1)))
            # 记录该物体 AUROC
            image_auroc_list.append(image_auroc)
            # 记录该物体 AP
            image_ap_list.append(image_ap)
        # 若评估模式为像素级
        elif args.metrics == 'pixel-level':
            # 计算像素级 AUROC
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            # 将 AUROC 添加到表格行
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            # 记录该物体 AUROC
            pixel_auroc_list.append(pixel_auroc)
            # 若需要计算 AUPRO
            if compute_pixel_aupro:
                # 计算像素级 AUPRO
                pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
                # 将 AUPRO 添加到表格行
                table.append(str(np.round(pixel_aupro * 100, decimals=1)))
                # 记录该物体 AUPRO
                pixel_aupro_list.append(pixel_aupro)
        # 若评估模式为图像+像素联合
        elif args.metrics == 'image-pixel-level':
            # 计算像素级 AUROC
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            # 将 AUROC 添加到表格行
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            # 记录该物体 AUROC
            pixel_auroc_list.append(pixel_auroc)
            # 若需要计算 AUPRO
            if compute_pixel_aupro:
                # 计算像素级 AUPRO
                pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
                # 将 AUPRO 添加到表格行
                table.append(str(np.round(pixel_aupro * 100, decimals=1)))
                # 记录该物体 AUPRO
                pixel_aupro_list.append(pixel_aupro)
            # 计算图像级 AUROC
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            # 将 AUROC 添加到表格行
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            # 记录该物体 AUROC
            image_auroc_list.append(image_auroc)
            # 计算图像级 AP
            image_ap = image_level_metrics(results, obj, "image-ap")
            # 将 AP 添加到表格行
            table.append(str(np.round(image_ap * 100, decimals=1)))
            # 记录该物体 AP
            image_ap_list.append(image_ap)

        # 将当前物体的表格行加入总表
        table_ls.append(table)

    # 若评估模式为图像级，构建最终表格
    if args.metrics == 'image-level':
        # 添加均值行（mean）
        table_ls.append(['mean',
                        str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(image_ap_list) * 100, decimals=1))])
        # 使用 tabulate 格式化表格
        results = tabulate(table_ls, headers=['objects', 'image_auroc', 'image_ap'], tablefmt="pipe")
    # 若评估模式为像素级
    elif args.metrics == 'pixel-level':
        # 构建均值行的前两项
        mean_row = ['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1))]
        # 定义表头
        headers = ['objects', 'pixel_auroc']
        # 若需要计算 AUPRO 且列表非空
        if compute_pixel_aupro and pixel_aupro_list:
            # 加入 AUPRO 均值
            mean_row.append(str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)))
            # 加入 AUPRO 表头
            headers.append('pixel_aupro')
        # 添加均值行
        table_ls.append(mean_row)
        # 格式化表格
        results = tabulate(table_ls, headers=headers, tablefmt="pipe")
    # 若评估模式为图像+像素联合
    elif args.metrics == 'image-pixel-level':
        # 构建均值行的前两项
        mean_row = ['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1))]
        # 定义表头
        headers = ['objects', 'pixel_auroc']
        # 若需要计算 AUPRO 且列表非空
        if compute_pixel_aupro and pixel_aupro_list:
            # 加入 AUPRO 均值
            mean_row.append(str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)))
            # 加入 AUPRO 表头
            headers.append('pixel_aupro')
        # 追加图像级 AUROC 与 AP 均值
        mean_row.extend([
            str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(image_ap_list) * 100, decimals=1))
        ])
        # 追加图像级表头
        headers.extend(['image_auroc', 'image_ap'])
        # 添加均值行
        table_ls.append(mean_row)
        # 格式化表格
        results = tabulate(table_ls, headers=headers, tablefmt="pipe")
    # 将最终结果写入日志
    logger.info("\n%s", results)


# ========== 主入口 ==========
# 若当前文件作为主脚本运行
if __name__ == '__main__':
    # 创建参数解析器
    parser = argparse.ArgumentParser("MRAD Testing", add_help=True)
    # ---------- 路径类参数 ----------
    # 测试数据集路径
    parser.add_argument("--data_path", type=str, default="./data/MVTEC", help="path to test dataset")
    # 结果保存路径
    parser.add_argument("--save_path", type=str, default='./results/test_on_mvtec', help='path to save results')
    # 模型权重 checkpoint 路径
    parser.add_argument("--checkpoint_pPath", type=str,
        default='./checkpoints/test_on_mvtec.pth', help='path to checkpoint')
    # 缓存文件所在目录
    parser.add_argument("--cache_dir", type=str, default='./cache', help='directory for cache files')
    # ---------- 模型参数 ----------
    # 数据集名称
    parser.add_argument("--dataset", type=str, default='mvtec')
    # 使用的特征层列表
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    # 输入图像尺寸
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    # 可学习文本嵌入深度
    parser.add_argument("--depth", type=int, default=9, help="learnable_text_embedding_depth")
    # 提示长度
    parser.add_argument("--n_ctx", type=int, default=12, help="prompt length")
    # 可学习文本嵌入长度
    parser.add_argument("--t_n_ctx", type=int, default=4, help="learnable_text_embedding_length")
    # 特征图使用的层
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3], help="feature map layers")
    # 评估指标模式
    parser.add_argument("--metrics", type=str, default='image-pixel-level', help='metrics: image-level, pixel-level, image-pixel-level')
    # 随机种子
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    # 高斯滤波 sigma
    parser.add_argument("--sigma", type=int, default=4, help="gaussian filter sigma")
    # 融合权重系数 k
    parser.add_argument("--k", type=float, default=0.7, help="fusion weight (0.5, 0.7, 0.8)")
    # 计算设备
    parser.add_argument("--device", type=str, default='cuda:0')
    # 是否开启可视化
    parser.add_argument("--visulize_bool", type=bool, default=False)
    # 是否计算像素级 AUPRO
    parser.add_argument("--compute_pixel_aupro", type=bool, default=True, help="compute pixel-level AUPRO metric in addition to AUROC")
    # 模型类型（三种模式）
    parser.add_argument("--model_type", type=str, default='mrad-clip',
        choices=['mrad-clip', 'mrad-ft', 'mrad-tf'],
        help='Model type: mrad-clip (full), mrad-ft (fine-tuned), mrad-tf (train-free)')
    # 解析命令行参数
    args = parser.parse_args()
    # 打印所有参数
    print(args)
    # 设置随机种子
    setup_seed(args.seed)
    # 调用测试主函数
    test(args)
