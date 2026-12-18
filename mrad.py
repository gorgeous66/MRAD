# 导入 tqdm 进度条
from tqdm import tqdm
# 导入 time（本文件未使用，残留导入）
import time
# 导入 PyTorch 主库
import torch
# 导入函数式接口（用于 one_hot / interpolate / softmax）
import torch.nn.functional as F
# 导入 nn 命名空间
import torch.nn as nn
# 从 models.mlp 导入多尺度邻域平均工具
from models.mlp import average_neighbor
# ⚠️ 重复导入 torch / F / tqdm（无害但冗余）
import torch
import torch.nn.functional as F
from tqdm import tqdm
# 导入 KMeans（本文件未使用，残留导入）
from sklearn.cluster import KMeans



# 构建图像级记忆库：把训练集/测试集每张图的 CLS 特征与其标签打包成 (N,768) 和 (N,2)
def build_cache_model(load_cache = False,  clip_model = None, train_loader_cache = None,device = None,dir=None):
    # 缓存文件路径
    cache_dir = dir
    # 若不允许加载缓存（说明要重新构建）
    if load_cache == False:    
        # 初始化特征容器
        cache_keys = []
        # 初始化标签容器
        cache_values = []

        # 主干冻结，全程 no_grad 省显存
        with torch.no_grad():
            # 原注释：Data augmentation for the cache model（历史注释，实际无增强）
            # 每张图的特征容器
            train_features = []
            # 每张图的标签容器
            train_labels = []
            # 遍历训练/测试集 DataLoader
            for items in tqdm(train_loader_cache):
                # 取图像张量并送设备
                images = items['img'].to(device)
                # 取异常标签（0/1）并送设备
                labels =  items['anomaly'].to(device)
                # 只取 CLS 特征（其余三个返回值丢弃）
                image_features,_ ,_,_= clip_model.encode_image(images,[6, 12, 18, 24],DPAM_layer=24)
                # 对 CLS 特征做 L2 归一化( 沿最后一维（特征维）算每个样本的欧氏范数，再用它去除整行 )，便于用点积当余弦相似度
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # 追加到容器
                train_features.append(image_features)
                # 追加标签
                train_labels.append(labels)
            # 拼接成 (N, 768)
            cache_keys = torch.cat(train_features, dim=0)
            # 拼接标签成 (N,)，转 int64（one_hot 要求）
            raw_labels = torch.cat(train_labels, dim=0).to(torch.int64)
            # one-hot 成 (N, 2)；正常图像对应 [1, 0]。异常图像对应 [0, 1]。
            cache_values = F.one_hot(raw_labels, num_classes=2).float().to(device)
        # 打包成字典
        cache_dict = {
            "keys": cache_keys,
            "values": cache_values
        }

        # 写到磁盘
        torch.save(cache_dict, cache_dir)

    # 若允许加载已有缓存
    else:
        # 直接读盘
        cache_dict = torch.load(cache_dir)
        # 取出 keys 并送设备
        cache_keys = cache_dict["keys"].to(device)
        # 取出 values 并送设备
        cache_values = cache_dict["values"].to(device)
    # 返回图像级记忆库
    return cache_keys, cache_values


# 构建 patch 级记忆库：每张图取"异常区域均值"+"正常区域均值"各 1 个 token
def build_patch_cache_model(load_cache = False,  clip_model = None, train_loader_cache = None,device = None,dir=None):
    # 缓存文件路径
    cache_dir = dir
    # 若要重新构建
    if load_cache == False:    
        # 初始化特征容器
        cache_keys = []
        # 初始化标签容器
        cache_values = []

        # 主干冻结
        with torch.no_grad():
            # 原注释：Data augmentation for the cache model（实际无增强）
            # 特征容器
            train_features = []
            # 标签容器
            train_labels = []
            # 遍历数据
            for items in tqdm(train_loader_cache):
                # 图像
                images = items['img'].to(device)
                # 标签
                labels =  items['anomaly'].to(device)# b
                # 掩码 (B,518,518)
                gt = items['img_mask'].squeeze().to(device) # b 518 518
                # 二值化：>0.5 → 1
                gt[gt > 0.5] = 1
                # 二值化：<=0.5 → 0
                gt[gt <= 0.5] = 0
                # 编码图像，取第 24 层 patch 特征和其投影
                image_fe,patch_features ,_,patch_projections = clip_model.encode_image(images,[6, 12, 18, 24],DPAM_layer=24)
                #取最后一层 patch 特征 (B,1369,1024)
                patch_feature = patch_features[3]
                #TODO 为什么取最后一层进行平滑？
                """
                取第 24 层是因为它语义最强、最适合与文本对齐；而做平滑是因为深层特征过度全局化，
                需要通过邻域聚合重新注入局部空间上下文，从而让异常热力图的定位更精准、边缘更清晰。
                如果是微小瑕疵（如小孔洞），需要小尺度，否则单个 patch 的感受野太大，包含了过多正常背景，导致特征被稀释。
                如果是大面积/长条缺陷（如长划痕），需要大尺度，否则单个 patch 的感受野又太小，无法看到缺陷的全貌。
                """
                # 多尺度邻域平滑
                patch_feature = average_neighbor(patch_feature)
                # 原注释：patch_feature = patch_feature / ...（归一化被注释掉了，稍后按区域均值再归一化）
                # 原注释：b 1369 1024
                # 把 (B,518,518) 掩码下采样到 37×37 网格，与 patch token 对齐
                gt_resized = F.interpolate(gt.unsqueeze(1), size=(37, 37), mode='bilinear', align_corners=False)
                # 去掉 channel 维，得到 (B,37,37)
                gt_resized = gt_resized.squeeze(1)  # (B, 37, 37)

                # 逐样本处理
                for i in range(images.size(0)):
                    # 取第 i 个样本的 patch token (1369, 1024)
                    patch = patch_feature[i]              # (1369, 768)
                    # reshape 成网格 (37,37,1024)
                    patch = patch.view(37, 37, -1)        # (37, 37, 768)
                    # 取该样本的掩码 (37,37)
                    mask = gt_resized[i]                 # (37, 37)

                    # 异常区域 mask（严格 ==1 才算）
                    pos_mask = (mask == 1)               # abnormal
                    # 正常区域 mask（严格 ==0 才算）
                    neg_mask = (mask == 0)               # normal

                    # 若存在异常区域
                    if pos_mask.sum() > 0:
                        # 取所有异常 patch 特征 (n_pos, 1024)
                        pos_feat = patch[pos_mask]    # (n_pos, 768)
                        # 区域均值 (1, 1024)
                        pos_feat = pos_feat.mean(dim = 0, keepdim=True)
                        # L2 归一化
                        pos_feat = pos_feat / pos_feat.norm(dim=-1, keepdim=True)
                        # 加入容器
                        train_features.append(pos_feat)  # anomaly → 1
                        # 追加异常标签 1
                        train_labels.append(torch.tensor([1], device=device))  # anomaly → 1

                    # 若存在正常区域
                    if neg_mask.sum() > 0:
                        # 取所有正常 patch 特征
                        neg_feat = patch[neg_mask]      # (n_neg, 768)
                        # 区域均值
                        neg_feat = neg_feat.mean(dim = 0, keepdim=True)
                        # L2 归一化
                        neg_feat = neg_feat / neg_feat.norm(dim=-1, keepdim=True)
                        # 加入容器
                        train_features.append(neg_feat)  # normal → 0
                        # 追加正常标签 0
                        train_labels.append(torch.tensor([0], device=device))  # normal → 0

            # 拼接成 (M, 1024)
            cache_keys = torch.cat(train_features, dim=0)
            # 拼接标签 (M,)
            raw_labels = torch.cat(train_labels, dim=0).to(torch.int64)
            # one-hot (M,2)，将raw_labels[i]置为1，raw_labels[1，1，0，0]变为[[0., 1.],[0., 1.],[1., 0.]，[1., 0.]]
            cache_values = F.one_hot(raw_labels, num_classes=2).float().to(device)
        # 打包
        cache_dict = {
            "keys": cache_keys,
            "values": cache_values
        }

        # 写盘
        torch.save(cache_dict, cache_dir)

    # 读盘分支
    else:
        # 读盘
        cache_dict = torch.load(cache_dir)
        # keys 送设备
        cache_keys = cache_dict["keys"].to(device)
        # values 送设备
        cache_values = cache_dict["values"].to(device)
    # 返回 patch 级记忆库
    return cache_keys, cache_values

# 计算图像级异常 logits：CLS 特征与记忆库相似度 → softmax 加权投票
def compute_socre(image_features, cache_keys, cache_values, device, proj=None, need_mask=False, is_train=False, use_proj=True):
    # 原注释：scale = 768**-0.5（未启用）
    # 原始相似度 (B, N)，未投影
    ori_sim_weights = torch.matmul(image_features, cache_keys.to(device).t())#b n
    # 占位 loss（本函数不产生可训练 loss）
    loss_keys = torch.tensor(0.0, device=device)

    # 若启用投影且提供了投影器
    if use_proj and proj is not None:
        # 用 MLP 对 image 和 cache 分别投影（mlp1 / mlp2）
        image_features_proj, cache_keys_proj = proj(image_features, cache_keys)
        # 投影后的相似度 (B, N), sim_weights=QK^T
        sim_weights = torch.matmul(image_features_proj, cache_keys_proj.to(device).t())#b n
    # 否则
    else:
        # 直接用原始相似度
        sim_weights = ori_sim_weights

    # 若需要做屏蔽（避免自匹配/过度自信）
    if need_mask:
        # 沿 N 维取 95 分位阈值 (B,1),图像级分类的屏蔽比例设为 5%，将像素级分割的屏蔽比例设为 20%
        th = torch.quantile(ori_sim_weights, 0.95, dim=-1, keepdim=True)
        # top 5% 的候选被标记
        mask = ori_sim_weights>th    #default 0.9
        # 统计被屏蔽的数量（调试用，未使用）
        mask_counts = mask.sum(dim=1)
        # 原注释：print(mask_counts)（debug）
        # 原注释：print(mask.nonzero())（debug）
        # 把 top 5% 相似度填 -inf（softmax 后权重为 0）
        sim_weights = sim_weights.masked_fill(mask, float('-inf'))
    # 在候选维上 softmax，得到 (B, N) 的加权系数
    sim_weights = F.softmax(sim_weights, dim=-1)
    # 原注释：sim_weights = 0.005*torch.exp((sim_weights-1))（未启用的备选方案）
    # 用加权系数对缓存标签投票，得到 (B, 2) logits;注意力的计算公式sim_weights=QK^T、cache_values=V
    # cache_values的维度是（n，2）。正常图像对应 [1, 0]，异常图像对应 [0, 1]。logits（b，2），例如【0.8，0.2】表示正常0.8
    logits = torch.matmul(sim_weights, cache_values.to(device).float())
    # 返回 logits 与占位 loss
    return logits, loss_keys

# 计算 patch 级异常 logits，并（可选）生成用于 prompt 的"正常/异常"双 token
def compute_patch_socre(patch_features, cache_keys, cache_values, ori_sim_weights=None,
        device=None, proj=None, need_mask=False, patch_projection=False, gt_mask=None,
        anomaly_threshold=0.5, is_mradft=False, use_proj=True):

    # 原始相似度 (B, 1369, M) ；matmul本质上是计算两个张量中向量的点积（乘法）。 M 代表 Memory Bank（缓存库）中正常特征的数量
    # 为什么能表示相似度：因为patch_features和cache_keys都进行了L2归一化，cos(θ)=A⋅B/(∥A∥∥B∥)=A⋅B
    ori_sim_weights = torch.matmul(patch_features, cache_keys.to(device).t())#b 1369 n（第 b 张图像的第 n 个 Patch，与缓存库中第 m 个正常特征的点积（即余弦相似度））

    # 若启用投影：优化 Query 和 Key 的匹配
    if use_proj and proj is not None:
        # 用第 0 个分支投影 patch 特征，Q=QW
        patch_features_proj = proj(patch_features, 0)
        # 用第 1 个分支投影 cache keys，K=KW
        cache_keys_proj = proj(cache_keys, 1)
        # 投影后相似度 (B, 1369, M);其实就是[QK^T]，Q是测试图像提取出的查询特征，K 是记忆库中的特征
        sim_weights = torch.matmul(patch_features_proj, cache_keys_proj.T.to(device))# b 1369 n
    # 否则
    else:
        # 用原始相似度
        sim_weights = ori_sim_weights

    # 保存一份未屏蔽的版本（供外部诊断）
    finetune_sim_weights = sim_weights.clone()
    # 若需要屏蔽；推理时取消这种屏蔽，恢复完整的记忆检索
    if need_mask:
        # 沿 M 维取 80 分位阈值 (B, 1369, 1)，之后将相似度较低的 80% 视为“不相关”或“异常干扰”。逐 (b,i)进行阈值分割[b属于B,i属于1369]
        # 并且该80和论文的80%对应不上，因为quantile实际是在位置 = 0.8 * (M-1)进行划分，而不是0.8*M
        th = torch.quantile(ori_sim_weights, 0.8, dim=-1, keepdim=True)
        # 原注释：test mvtec when test visa be setted 0.85 memclip be setted 0.95
        # top 20% 被标记
        mask = ori_sim_weights > th#test mvtec     when test visa be setted  0.85 memclip be setted 0.95
        # 统计被屏蔽数量（调试用，未使用）
        mask_counts = mask.sum(dim=1)
        # 原注释：print(mask_counts)（debug）
        # 原注释：mask = mask.unsqueeze(1).expand(...)（未启用的另一种屏蔽方式）
        # 把 top 20% 相似度填 -inf：负无穷大，
        """
        在 Softmax 之后，所有被填充为 -inf 的位置，其权重都会变成 0。不参与后续计算
        作者希望避免模型过度依赖最容易匹配的记忆项，例如训练样本与自身对应或与自身极其相似的特征，导致模型走捷径。
        屏蔽这些匹配项后，模型必须更多地利用其他记忆项提供的信息来学习正常与异常之间的区别。
        """
        sim_weights = sim_weights.masked_fill(mask, float('-inf')) 
    # 原注释：similary_sum = torch.matmul(sim_weights, ...)（未启用）
    # 在候选维上 softmax
    sim_weights = F.softmax(sim_weights, dim=-1)
    # 加权投票得到 (B, 1369, 2) logits；高相似度（正常）区域被屏蔽（权重为 0）,注意力输出，
    # 根据与该 Patch 最不相似（或未被屏蔽）的那些缓存样本的标签，来推断当前 Patch 的类别。
    logits = torch.matmul(sim_weights, cache_values.to(device).float())  # (b, 1369, 2)

    # （以下整段为被注释掉的加权聚合方案，供实验备选）
    # anomaly_weights = logits[:, :, 1]
    # anomaly_weights = logits.permute(0, 2, 1)
    # new_weights = anomaly_weights*(anomaly_weights.softmax(dim=-1))
    # new_weights = anomaly_weights*(anomaly_weights/anomaly_weights.sum(dim=-1, keepdim=True))
    # new_patch_features = torch.matmul(new_weights, patch_projection)
    # new_patch_features = 0

    # 若不是 mrad-ft 模式（即 mrad-clip，需要生成 prompt token）
    if not is_mradft:
        # 取异常通道概率 (B, 1369)
        anomaly_probs = logits[:, :, 1]
        # 把阈值转成与概率同设备的张量
        anomaly_threshold = torch.tensor(anomaly_threshold, device=anomaly_probs.device, dtype=anomaly_probs.dtype)
        # 概率 > 阈值 → 异常区域 (B, 1369)
        anomaly_area = (anomaly_probs > anomaly_threshold).float()  # (B, 1369)
        # 其余为正常区域
        normal_area  = 1.0 - anomaly_area

     
        # 扩成 (B, 1369, 1)，用于广播相乘
        anomaly_mask = anomaly_area.unsqueeze(-1)  # (B, 1369, 1)
        # 正常区域 mask
        normal_mask  = normal_area.unsqueeze(-1)

 
        # 对 DAPM 投影特征按区域加权求和 (B, 768);按照匹配权重对对应的标签进行加权汇总
        anomaly_feat_sum = (patch_projection * anomaly_mask).sum(dim=1)  # (B, 768)
        # 正常区域加权和
        normal_feat_sum  = (patch_projection * normal_mask).sum(dim=1)


        # 区域计数（clamp 防 0 除）(B, 1)
        anomaly_count = anomaly_mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        # 正常区域计数
        normal_count  = normal_mask.sum(dim=1).clamp(min=1.0)


        # 区域均值 (B, 768)
        anomaly_token = anomaly_feat_sum / anomaly_count  # (B, 768)
        # 正常区域均值
        normal_token  = normal_feat_sum / normal_count


        # 空集时置 0（避免出现"虚假均值"），anomaly_token[tensor([False, True, False])] = 0.0把true对应的下标anomaly_token[i]置为0
        anomaly_token[anomaly_mask.sum(dim=1).squeeze(-1) == 0] = 0.0
        # 空集时置 0
        normal_token[normal_mask.sum(dim=1).squeeze(-1) == 0] = 0.0

        # 堆成 (B, 2, 768)：第 0 通道正常、第 1 通道异常
        new_patch_features = torch.stack([normal_token, anomaly_token], dim=1)  # (B, 2, 768)
    # 若是 mrad-ft 模式
    else:
        # 不生成 prompt token，返回标量 0 占位
        new_patch_features = 0
        # 原注释：print("new_patch_features is 0")（debug）
    # 返回 4 个对象，注意力、patch特征（正常、异常）、原始patch和数据库的相似度、QK经投影矩阵后的相似度
    return logits,new_patch_features,ori_sim_weights,finetune_sim_weights

