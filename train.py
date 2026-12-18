# 导入自研的 AnomalyCLIP 库（CLIP 主干、DAPM 适配器、相似度图工具函数等都在这里）
import AnomalyCLIP_lib
# 导入 PyTorch 核心库，用于张量运算、优化器、模型保存等
import torch
# 导入命令行参数解析库
import argparse
# 导入 torch 的函数式接口，这里主要用于 F.cross_entropy
import torch.nn.functional as F
# 导入 AnomalyCLIP 的可学习提示学习器（生成可训练文本 prompt）
from models.prompt_learner import AnomalyCLIP_PromptLearner
# 导入两种损失函数：FocalLoss（缓解正负样本不均衡）和 BinaryDiceLoss（区域重叠损失）
from utils.loss import FocalLoss, BinaryDiceLoss
# 导入图像预处理：normalize（归一化）与 get_transform（按参数构造训练/测试变换）
from utils.transforms import normalize, get_transform
# 导入自定义数据集类，负责按数据集名加载图片/标签/掩码
from utils.dataset import Dataset
# 导入日志工具，按 save_path 创建 logger
from utils.logger import get_logger
# 导入进度条工具
from tqdm import tqdm
# 导入 numpy，用于随机种子设置和均值统计
import numpy as np
# 导入 os，用于路径拼接和创建目录
import os
# 导入 random，用于设置 Python 随机种子
import random
# 导入 MRAD 相关组件：AnomalyMLP/prompt 偏置投影、MLP/Projector 分类投影、邻域平滑
from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
# 导入 MRAD 核心函数：构建图像/图像块记忆库、计算图像/图像块异常分数
from mrad import build_cache_model, compute_socre, compute_patch_socre, build_patch_cache_model

# 定义随机种子设置函数，保证实验可复现
def setup_seed(seed):
    # 设置 PyTorch CPU 随机种子
    torch.manual_seed(seed)
    # 设置所有 GPU 的随机种子
    torch.cuda.manual_seed_all(seed)
    # 设置 numpy 随机种子
    np.random.seed(seed)
    # 设置 Python 标准库 random 随机种子
    random.seed(seed)
    # 强制 cuDNN 使用确定性算法（可复现但可能稍慢）
    torch.backends.cudnn.deterministic = True
    # 关闭 cuDNN 自动寻找最优卷积算法（否则会引入非确定性）
    torch.backends.cudnn.benchmark = False

# 定义训练主函数，args 为命令行参数
def train(args):
    # 在 save_path 下创建 logger，用于记录训练日志
    logger = get_logger(args.save_path)
    # 构造数据预处理与目标变换
    preprocess, target_transform = get_transform(args)
    # 选择设备：有 GPU 用 args.device，否则回退到 CPU
    device = args.device if torch.cuda.is_available() else "cpu"
    # 取出模型类型（'mrad-ft' 或 'mrad-clip'），决定训练阶段与优化器
    model_type = args.model_type

    # 组装 AnomalyCLIP 结构设计参数（决定提示长度、可学习文本嵌入深度等）
    AnomalyCLIP_parameters = {
        # 提示（prompt）长度，即可学习的上下文 token 数
        "Prompt_length": args.n_ctx,
        # 可学习文本嵌入的深度（插入到 CLIP 文本编码器的第几层）
        "learnabel_text_embedding_depth": args.depth,
        # 可学习文本嵌入的长度
        "learnabel_text_embedding_length": args.t_n_ctx
    }

    # 加载 CLIP 主干（ViT-L/14@336px）并注入 AnomalyCLIP 的 DAPM 设计；第二个返回值是预处理，这里丢弃
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters)
    # 将主干切到评估模式（主干全程冻结，不参与梯度更新）
    model.eval()

    # 构造训练数据集（按 dataset 名称加载对应数据）
    train_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.dataset)
    # 构造 DataLoader，打乱训练样本
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    # 数据集名（用于缓存文件命名）
    dataset_name = args.dataset
    # 缓存名（这里与数据集名相同）
    cache_name = dataset_name

    # 初始化模型组件（注释原文）
    # 图像块投影头：把 1024 维 patch 特征投影到 768 维，length=2 表示输出两个头（正常/异常）
    # TODO：one-hot 标签？e_norm=[1,0] 
    patch_proj = Projector(1024, 768, length=2)
    # 图像级投影头：用于图像级分类（正常/异常）
    image_proj = MLP()
    # 把 patch 投影头移到目标设备
    patch_proj.to(device)
    # 把图像投影头移到目标设备
    image_proj.to(device)

    # mrad-clip 模式需要额外组件（注释原文）
    if model_type == 'mrad-clip':
        # prompt 偏置投影网络：根据 patch 特征生成 prompt 的偏置；(B, 2, d_model)
        prompt_proj = AnomalyMLP()
        # 构造可学习提示学习器（先把主干放到 CPU 再构造，避免显存峰值）
        prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
        # 把提示学习器移到目标设备
        prompt_learner.to(device)
        # 把 prompt 偏置投影网络移到目标设备
        prompt_proj.to(device)

    # 把 CLIP 主干移到目标设备（前面构造 prompt_learner 时被临时挪到了 CPU）
    model.to(device)
    # TODO DAPM是什么？ 在第 24 层视觉 Transformer 上替换/注入 DAPM 模块
    model.visual.DAPM_replace(DPAM_layer=24)

    # 损失函数：焦点损失（原注释）
    loss_focal = FocalLoss()
    # 损失函数：二值 Dice 损失（原注释）
    loss_dice = BinaryDiceLoss()

    # 分别单独eval跑一次初版model构造两个记忆库作为初始数据
    # 构建/加载图像级记忆库（原注释）
    cache_keys, cache_values = build_cache_model(
        # 是否从磁盘加载已有缓存
        load_cache=True, clip_model=model, train_loader_cache=train_dataloader,
        # 设备与缓存文件路径
        device=device, dir=os.path.join(args.cache_dir, f'cache_model_{dataset_name}.pt')
    )
    # 构建/加载图像块级记忆库（用于像素级分割）
    cache_keys_patch, cache_values_patch = build_patch_cache_model(
        # 是否从磁盘加载已有缓存
        load_cache=True, clip_model=model, train_loader_cache=train_dataloader,
        # 设备与缓存文件路径
        device=device, dir=os.path.join(args.cache_dir, f'cache_patch_model_{dataset_name}.pt')
    )
    # 打印图像级缓存键的形状，便于核对
    print(f"cache_key: {cache_keys.shape}")
    # 打印图像块级缓存键的形状，便于核对
    print(f"cache_keys_patch: {cache_keys_patch.shape}")

    # 根据模型类型决定总训练轮数（原注释）
    if model_type == 'mrad-ft':
        # mrad-ft 只训练投影头(查询特征和记忆特征上加入可学习的线性映射)，轮数为 ft_epochs（默认 1）
        total_epochs = args.ft_epochs  # default 1
    else:  # mrad-clip
        # mrad-clip 先 FT 阶段再 CLIP 阶段，轮数为两者之和（默认 1 + 5 = 6）
        total_epochs = args.ft_epochs + args.clip_epochs  # default 1 + 5 = 6

    # 第一阶段优化器：训练 patch_proj 与 image_proj（mrad-ft 阶段，原注释）
    optimizer_ft = torch.optim.Adam(
        # 把两个投影头的参数合并成一个参数组
        list(patch_proj.parameters()) + list(image_proj.parameters()),
        # 学习率与 Adam 的 beta 参数
        lr=args.learning_rate, betas=(0.5, 0.999)
    )
    # 学习率动态调节器，仅在独立 mrad-ft 训练时启用余弦学习率衰减（原注释）
    if model_type == 'mrad-ft':
        # 计算 FT 阶段总步数 = 轮数 × 每轮 batch 数
        ft_total_steps = args.ft_epochs * len(train_dataloader)
        # 构造余弦退火调度器，最低学习率 1e-6
        scheduler_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_ft, T_max=ft_total_steps, eta_min=1e-6
        )

    # 第二阶段优化器：训练 prompt_learner 与 prompt_proj（mrad-clip 阶段，原注释）
    if model_type == 'mrad-clip':
        # 把提示学习器和 prompt 偏置投影网络的参数合并成一个参数组
        optimizer_clip = torch.optim.Adam(
            list(prompt_learner.parameters()) + list(prompt_proj.parameters()),
            lr=args.learning_rate, betas=(0.5, 0.999)
        )

    # 外层轮次循环，用 tqdm 显示进度
    for epoch in tqdm(range(total_epochs)):
        # 主干保持评估模式（冻结，不做 dropout/bn 更新）
        model.eval()
        # patch 投影头切到训练模式
        patch_proj.train()
        # 图像投影头切到训练模式
        image_proj.train()

        # mrad-clip 模式下，提示学习器与 prompt 偏置网络也切训练模式
        if model_type == 'mrad-clip':
            # 提示学习器进入训练模式
            prompt_learner.train()
            # prompt 偏置投影网络进入训练模式
            prompt_proj.train()

        # 记录总损失
        loss_list = []
        # 记录分割损失
        seg_loss_list = []
        # 记录 CLIP 对齐损失
        clip_loss_list = []

        # 判断当前轮是否属于 FT 阶段（前 ft_epochs 轮）
        is_ft_stage = (epoch < args.ft_epochs)

        # 遍历训练数据（用 tqdm 显示 batch 进度）
        # 一个轻量级的 Python 进度条库。它接收一个可迭代对象（如 DataLoader），返回一个代理迭代器。
        for items in tqdm(train_dataloader):
            # 取出图像张量并送到设备
            image = items['img'].to(device)
            # 取出图像级标签（0/1），暂留 CPU
            label = items['anomaly']
            # 取出像素级掩码，去掉多余维度并送到设备；squeeze移除其所有大小为 1 的冗余维度，例(B, 1, 1, W)→(B, W)
            gt = items['img_mask'].squeeze().to(device)
            # 把掩码二值化：大于 0.5 记为 1
            gt[gt > 0.5] = 1
            # 把掩码二值化：小于等于 0.5 记为 0
            gt[gt <= 0.5] = 0

            # 主干前向不建计算图，节省显存（主干冻结）
            with torch.no_grad():
                # 编码图像，返回图像级特征、多层 patch 特征、CLS token、以及 DAPM 后的 patch 投影
                image_features, patch_features, all_cls_tokens, patch_projections = model.encode_image(
                    image, args.features_list, DPAM_layer=24
                )

            # 取最后一层（索引 3，对应第 24 层）的 patch 投影
            patch_pojection = patch_projections[3]
            # 对 patch 投影做邻域平均平滑
            patch_pojection = average_neighbor(patch_pojection)
            # 对平滑后的 patch 投影做 L2 归一化
            patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)

            # 取最后一层的 patch 特征
            patch_f_bia = patch_features[3]
            # 对 patch 特征做邻域平均平滑
            patch_f_bia = average_neighbor(patch_f_bia)
            # 对平滑后的 patch 特征做 L2 归一化
            patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)

            # 计算分割 logits（原注释）
            seg_logit, patch_f_bia, _, _ = compute_patch_socre(
                # 输入 patch 特征、图像块记忆库
                patch_f_bia, cache_keys_patch, cache_values_patch,
                # 设备、patch 投影头、是否需要掩码、DAPM patch 投影、是否使用投影
                device=device, proj=patch_proj, need_mask=True,
                patch_projection=patch_pojection, use_proj=True
            )
            # 把相似度图 reshape 成 B,H,W,2 再 permute 成 B,2,H,W，作为分割 logits，还原到原图大小以进行异常分割
            seg_similarity_map = AnomalyCLIP_lib.get_similarity_map(seg_logit, args.image_size).permute(0, 3, 1, 2)

            # 分割损失 = 焦点损失（整体）+ Dice 损失（异常通道）
            seg_loss = loss_focal(seg_similarity_map, gt) + loss_dice(seg_similarity_map[:, 1, :, :], gt)
            # 记录分割损失数值
            seg_loss_list.append(seg_loss.item())

            # 分支一：FT 阶段
            if is_ft_stage:
                # 第一阶段：训练 patch_proj（分割）与 image_proj（分类）（原注释）
                # 分类损失（原注释）
                # 图像级特征做 L2 归一化
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                # 用图像记忆库计算分类 logits（proj=image_proj，训练模式下需要梯度）
                logits, _ = compute_socre(image_features, cache_keys, cache_values, device, proj=image_proj, need_mask=True, is_train=False)
                # 温度缩放：除以 0.07（等价乘 1/0.07）
                logits = logits / 0.07
                # 交叉熵分类损失（squeeze 去掉多余维度）,logits:(B,2)
                image_loss = F.cross_entropy(logits.squeeze(), label.long().to(device))

                # 总损失 = 分割损失 + 分类损失（原注释）
                total_loss = seg_loss + image_loss

                # 清空第一阶段优化器梯度
                optimizer_ft.zero_grad()
                # 反向传播
                total_loss.backward()
                # 更新参数
                optimizer_ft.step()
                # 独立 mrad-ft 模式下按步更新学习率调度器
                if model_type == 'mrad-ft':
                    scheduler_ft.step()
                # 记录总损失
                loss_list.append(total_loss.item())
            # 分支二：CLIP 阶段（仅在 mrad-clip 且 epoch >= ft_epochs 时进入）
            else:
                # 第二阶段：训练 prompt_learner 与 prompt_proj（mrad-clip，原注释）
                # 冻结 patch_proj（原注释）
                for param in patch_proj.parameters():
                    # 把每个参数的 requires_grad 置为 False
                    param.requires_grad = False

                # 用 patch 特征的两个头生成 prompt 偏置
                bias = prompt_proj(patch_f_bia[:, 0, :], patch_f_bia[:, 1, :])
                # 用提示学习器生成可学习 prompt 及其 token 化结果、复合文本提示
                prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
                # 用 AnomalyCLIP 的可学习文本编码器编码 prompt，得到文本特征并转 float，
                #TODO text_features的维度是多少？
                text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
                # 文本特征做 L2 归一化
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                # 计算 CLIP 对齐损失（原注释）
                # 初始化相似度图列表
                similarity_map_list = []
                # 遍历每一层 patch 特征
                for idx, patch_feature in enumerate(patch_projections):
                    # 只处理索引 >= feature_map_layer[3]（默认 3）的层，即最后一层
                    if idx >= args.feature_map_layer[3]:
                        # 邻域平均平滑
                        patch_feature = average_neighbor(patch_feature)
                        # L2 归一化
                        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                        # 计算 patch 特征与文本特征的相似度(B, N_i, N_t)
                        similarity = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features)
                        # 把相似度 reshape 成相似度图并 permute 成 B,2,H,W
                        similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size).permute(0, 3, 1, 2)
                        # 加入列表
                        similarity_map_list.append(similarity_map)

                # 初始化 CLIP 损失为 0
                clip_loss = 0
                # 对每个相似度图累加损失
                for sim_map in similarity_map_list:
                    # 焦点损失（整体）
                    clip_loss += loss_focal(sim_map, gt)
                    # Dice 损失（异常通道 vs 真值掩码）
                    clip_loss += loss_dice(sim_map[:, 1, :, :], gt)
                    # Dice 损失（正常通道 vs 反转掩码），实现双向监督
                    clip_loss += loss_dice(sim_map[:, 0, :, :], 1 - gt)

                # 记录 CLIP 损失数值
                clip_loss_list.append(clip_loss.item())

                # 清空第二阶段优化器梯度
                optimizer_clip.zero_grad()
                # 反向传播
                clip_loss.backward()
                # 更新参数
                optimizer_clip.step()
                # 记录损失
                loss_list.append(clip_loss.item())

        # 日志记录（原注释）
        # 每 print_freq 轮打印一次
        if (epoch + 1) % args.print_freq == 0:
            # 若处于 FT 阶段
            if is_ft_stage:
                # 若是独立 mrad-ft 训练，日志额外打印学习率
                if model_type == 'mrad-ft':
                    # 记录 FT 阶段的分割损失、总损失、当前学习率
                    logger.info('epoch [{}/{}] [FT Stage], seg_loss: {:.4f}, total_loss: {:.4f}, lr: {:.6f}'.format(
                        epoch + 1, total_epochs, np.mean(seg_loss_list), np.mean(loss_list),
                        optimizer_ft.param_groups[0]['lr']))
                # mrad-clip 的 FT 阶段日志（不打印学习率）
                else:
                    # 记录 FT 阶段的分割损失与总损失
                    logger.info('epoch [{}/{}] [FT Stage], seg_loss: {:.4f}, total_loss: {:.4f}'.format(
                        epoch + 1, total_epochs, np.mean(seg_loss_list), np.mean(loss_list)))
            # 若处于 CLIP 阶段
            else:
                # 记录 CLIP 阶段的平均对齐损失
                logger.info('epoch [{}/{}] [CLIP Stage], clip_loss: {:.4f}'.format(
                    epoch + 1, total_epochs, np.mean(clip_loss_list)))

        # 模型保存（原注释）
        # 每 save_freq 轮保存一次
        if (epoch + 1) % args.save_freq == 0:
            # 独立 mrad-ft：只保存两个投影头
            if model_type == 'mrad-ft':
                # 拼接检查点路径
                ckp_path = os.path.join(args.save_path, f'mrad_ft_epoch_{epoch + 1}.pth')
                # 保存 image_proj 与 patch_proj 的状态字典
                torch.save({
                    "image_proj": image_proj.state_dict(),
                    "patch_proj": patch_proj.state_dict()
                }, ckp_path)
            # mrad-clip：保存提示学习器、prompt 偏置网络与两个投影头
            else:  # mrad-clip
                # 拼接检查点路径
                ckp_path = os.path.join(args.save_path, f'mrad_clip_epoch_{epoch + 1}.pth')
                # 保存全部可训练组件
                torch.save({
                    "prompt_learner": prompt_learner.state_dict(),
                    "prompt_proj": prompt_proj.state_dict(),
                    "image_proj": image_proj.state_dict(),
                    "patch_proj": patch_proj.state_dict()
                }, ckp_path)

    # 最终保存（原注释）
    # 独立 mrad-ft 的最终模型
    if model_type == 'mrad-ft':
        # 最终检查点路径
        final_path = os.path.join(args.save_path, 'mrad_ft_final.pth')
        # 只保存两个投影头
        torch.save({
            "image_proj": image_proj.state_dict(),
            "patch_proj": patch_proj.state_dict()
        }, final_path)
        # 日志记录保存位置
        logger.info(f'MRAD-FT model saved to {final_path}')
    # mrad-clip 的最终模型
    else:
        # 最终检查点路径
        final_path = os.path.join(args.save_path, 'mrad_clip_final.pth')
        # 保存全部可训练组件
        torch.save({
            "prompt_learner": prompt_learner.state_dict(),
            "prompt_proj": prompt_proj.state_dict(),
            "image_proj": image_proj.state_dict(),
            "patch_proj": patch_proj.state_dict()
        }, final_path)
        # 日志记录保存位置
        logger.info(f'MRAD-CLIP model saved to {final_path}')


# 脚本直接运行时的入口 
if __name__ == '__main__':
    # 创建参数解析器，程序名 "MRAD Training"
    parser = argparse.ArgumentParser("MRAD Training", add_help=True)
    # 数据路径相关参数（原注释）
    # 训练集根目录
    # TODO /home/chen/research/datasets/raw/MRAD/VISA
    parser.add_argument("--data_path", type=str, default="./data/VISA", help="train dataset path")
    # 结果/检查点保存目录
    parser.add_argument("--save_path", type=str, default='./checkpoints/released', help='path to save results')
    # 记忆库缓存目录
    parser.add_argument("--cache_dir", type=str, default='./cache', help='directory for cache files')
    # 数据集名称（visa/mvtec 等）
    parser.add_argument("--dataset", type=str, default='visa', help="train dataset name")

    # 模型参数（原注释）
    # TODO(有什么用): 可学习文本嵌入深度 ；指可学习的文本提示向量被深度注入到了文本编码器的前 9 个 Transformer 层中
    parser.add_argument("--depth", type=int, default=9, help="learnable_text_embedding_depth")
    # 提示长度；文本编码器中每张图对应注入的 Token 数量。
    parser.add_argument("--n_ctx", type=int, default=12, help="Prompt_length")
    # 可学习文本嵌入长度：文本编码器中每层使用的可学习 Token 数量。
    parser.add_argument("--t_n_ctx", type=int, default=4, help="learnable_text_embedding_length")
    # 使用哪些特征图层的索引
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3], help="feature map layers")
    # 使用 ViT 的哪几层特征
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")

    # 训练参数（原注释）
    # 模型类型：mrad-ft（只训投影头【图像级和补丁级的映射层】）或 mrad-clip（两阶段）。
    parser.add_argument("--model_type", type=str, default='mrad-clip', choices=['mrad-ft', 'mrad-clip'],
                        help='Model type to train: mrad-ft or mrad-clip')
    # FT 阶段轮数（默认 1）
    parser.add_argument("--ft_epochs", type=int, default=1, help="epochs for FT stage (patch_proj training)")
    # CLIP 阶段轮数（默认 5）
    parser.add_argument("--clip_epochs", type=int, default=5, help="epochs for CLIP stage (prompt_learner + prompt_proj training)")
    # 学习率
    parser.add_argument("--learning_rate", type=float, default=0.0004, help="learning rate")
    # batch 大小
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    # 输入图像尺寸
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    # 日志打印频率（每多少轮）
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    # 模型保存频率（每多少轮）
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    # 随机种子
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    # 训练设备
    parser.add_argument("--device", type=str, default='cuda:0')

    # 解析命令行参数
    args = parser.parse_args()
    # 按种子设置所有随机源，保证可复现
    setup_seed(args.seed)
    # 创建保存目录（已存在则忽略）
    os.makedirs(args.save_path, exist_ok=True)
    # 调用训练主函数
    train(args)
