# 导入 PyTorch 的数据集基类模块（别名 data，后面继承 data.Dataset）
import torch.utils.data as data
# 导入 json，用于读取 meta.json
import json
# 导入 random（本文件中实际未使用，属残留导入）
import random
# 导入 PIL 的 Image，用于图像读取与掩码构造
from PIL import Image
# 导入 numpy，用于构造全 0 掩码、对掩码做阈值二值化
import numpy as np
# 导入 torch（本文件中未直接使用，属习惯性导入）
import torch
# 导入 os，用于路径拼接、目录判断
import os

# 定义“数据集名 → 类别列表 + 类别名到类别 id 映射”的工厂函数
def generate_class_info(dataset_name):
    # 初始化空字典，用于存放 类别名 → 整数 id 的映射
    class_name_map_class_id = {}
    # MVTec AD：15 个工业产品类别
    if dataset_name == 'mvtec':
        # 列出 MVTec 的全部类别名（顺序与 meta.json 中的顺序不同，但不影响 id 映射）
        obj_list = ['carpet', 'bottle', 'hazelnut', 'leather', 'cable', 'capsule', 'grid', 'pill',
                    'transistor', 'metal_nut', 'screw', 'toothbrush', 'zipper', 'tile', 'wood']
    # VisA：12 个类别
    elif dataset_name == 'visa':
        # 列出 VisA 的全部类别名
        obj_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    # MPDD：6 个金属零件类别
    elif dataset_name == 'MPDD':
        # 列出 MPDD 的类别名
        obj_list = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']
    # BTAD：3 个类别（用数字命名）
    elif dataset_name == 'BTAD':
        # 列出 BTAD 的类别名
        obj_list = ['01', '02', '03']
    # DAGM：10 个弱监督缺陷类别
    elif dataset_name == 'DAGM':
        # 列出 DAGM 的类别名
        obj_list = ['Class1','Class2','Class3','Class4','Class5','Class6','Class7','Class8','Class9','Class10']
    # SDD / KSDD / KSDD2：磁瓦缺陷数据集，只有单一类别
    elif dataset_name in ('SDD', 'KSDD', 'KSDD2'):
        # 单一类别名（带空格）
        obj_list = ['electrical commutators']
    # DTD：纹理缺陷数据集，选用了其中 12 种纹理
    elif dataset_name == 'DTD':
        # 列出 DTD 使用的子类别名
        obj_list = ['Woven_001', 'Woven_127', 'Woven_104', 'Stratified_154', 'Blotchy_099', 'Woven_068', 'Woven_125', 'Marbled_078', 'Perforated_037', 'Mesh_114', 'Fibrous_183', 'Matted_069']
    # colon：结肠息肉数据集（单一类别）
    elif dataset_name == 'colon':
        # 单一类别名
        obj_list = ['colon']
    # ISBI：皮肤病变数据集
    elif dataset_name == 'ISBI':
        # 单一类别名
        obj_list = ['skin']
    # Chest：胸部 X 光数据集
    elif dataset_name == 'Chest':
        # 单一类别名
        obj_list = ['chest']
    # thyroid：甲状腺超声数据集
    elif dataset_name == 'thyroid':
        # 单一类别名
        obj_list = ['thyroid']
    # HeadCT：头部 CT 数据集
    elif dataset_name == 'HeadCT':
        # 单一类别名
        obj_list = ['brain']
    # BrainMRI：脑部 MRI 数据集
    elif dataset_name == 'BrainMRI':
        # 单一类别名
        obj_list = ['brain']
    # Br35：脑肿瘤数据集（35 类？此处按单类处理）
    elif dataset_name == 'Br35':
        # 单一类别名
        obj_list = ['brain']
    # ClinicDB / ColonDB / Kvasir / Endo / CVC300：多种结肠息肉数据集，统一按 colon 处理
    elif dataset_name in ('ClinicDB', 'ColonDB', 'Kvasir', 'Endo','CVC300'):
        # 统一类别名
        obj_list = ['colon']
    # isic：ISIC 皮肤数据集
    elif dataset_name == 'isic':
        # 单一类别名
        obj_list = ['skin']
    # tn3k：甲状腺结节数据集
    elif dataset_name == 'tn3k':
        # 单一类别名
        obj_list = ['thyroid']
    # covid：COVID 胸片数据集
    elif dataset_name == 'covid':
        # 单一类别名
        obj_list = ['chest']
    # liver_ct：肝脏 CT 数据集
    elif dataset_name == 'liver_ct':
        # 单一类别名
        obj_list = ['liver_ct']
    # 把 obj_list 中每个类别名按出现顺序编号 0,1,2,... 写入映射字典
    for k, index in zip(obj_list, range(len(obj_list))):
        # 类别名 k → 整数 id index
        class_name_map_class_id[k] = index

    # 返回类别列表与映射字典
    return obj_list, class_name_map_class_id

# 定义数据集类，继承 torch.utils.data.Dataset
class Dataset(data.Dataset):
    # 构造函数：root 为数据集根目录（含 meta.json），transform/target_transform 为图像/掩码变换
    def __init__(self, root, transform, target_transform, dataset_name, mode='test'):
        # 保存数据集根目录
        self.root = root
        # 保存图像预处理流水线（可为 None）
        self.transform = transform
        # 保存掩码变换流水线（可为 None）
        self.target_transform = target_transform
        # 初始化样本列表，后面把所有类别的记录平铺进来
        self.data_all = []
        # 读取根目录下的 meta.json（⚠️ 文件句柄未显式关闭）
        meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
        # 取根目录最后一段作为数据集名（⚠️ 该变量后续未被使用，死代码）
        name = self.root.split('/')[-1]
        # 从顶层字典中取出指定阶段（train / test）的子字典
        meta_info = meta_info[mode]

        # 取出该阶段下所有类别名（dict 保序，顺序即 meta.json 中的写入顺序）
        self.cls_names = list(meta_info.keys())
        # 遍历每个类别，把该类别的样本列表合并到 data_all
        for cls_name in self.cls_names:
            # extend 而非 append：把列表内的每条样本记录逐个加入
            self.data_all.extend(meta_info[cls_name])
        # 记录样本总数
        self.length = len(self.data_all)

        # 生成类别列表与“类别名 → 类别 id”映射表
        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)
    # 实现 Dataset 必须的 __len__：返回样本总数
    def __len__(self):
        # 返回预计算的长度
        return self.length

    # 实现 Dataset 必须的 __getitem__：按索引取一条样本。__getitem__ 是 Python 的特殊方法（魔术方法），它定义了“用方括号取下标时该干什么”。写在类里，就让你自己造的对象支持 obj[0] 这种语法；
    def __getitem__(self, index):
        # 取出该索引对应的记录字典
        data = self.data_all[index]
        # 解包出五个字段：图片相对路径、掩码相对路径、类别名、缺陷类型名、是否异常
        img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
                                                              data['specie_name'], data['anomaly']
        # 用 root + 相对路径 打开图像（PIL 惰性读取，此时尚未解码像素）
        img = Image.open(os.path.join(self.root, img_path))
        # 若为正常样本（anomaly == 0）
        if anomaly == 0:
            # 直接构造一张与原图同尺寸的全 0（黑）灰度掩码，表示“无缺陷”
            img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
        # 若为异常样本
        else:
            # 若 mask_path 指向的是一个目录（异常情况/仅做分类时）
            if os.path.isdir(os.path.join(self.root, mask_path)):
                # just for classification not report error
                # 兜底：同样给一张全 0 掩码，避免读文件时报错，8 位灰度图（mode='L'）
                img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            # 正常情况：mask_path 是真实掩码文件
            else:
                # 读入掩码并转灰度，取数组后做 >0 二值化（得到 bool 数组）
                img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
                # 把 bool 转成 uint8 的 0/255，再包成 L 模式灰度图（保持二值语义）
                img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
        # transforms
        # 若有图像变换则应用（Resize → ToTensor → Normalize），否则保留 PIL 图
        img = self.transform(img) if self.transform is not None else img
        # 若有掩码变换且掩码非空则应用（Resize → CenterCrop → ToTensor），否则保留原样
        img_mask = self.target_transform(   
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        # 若掩码为 None 则替换成空列表（防御性写法，避免 DataLoader collate 报错）
        img_mask = [] if img_mask is None else img_mask
        # 返回一条样本字典：图像张量、掩码张量、类别名、异常标签、绝对路径、类别 id
        return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path), "cls_id": self.class_name_map_class_id[cls_name]}