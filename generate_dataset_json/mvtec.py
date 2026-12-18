# 导入 os 模块：用于列目录（os.listdir）、路径展开（os.path.expanduser）等文件系统操作
import os
# 导入 json 模块：用于把 Python 字典序列化为 JSON 字符串写入 meta.json
import json


# 定义求解器类：负责扫描 MVTec 数据集目录并生成 meta.json 元信息文件
class MVTecSolver(object):
    # 类属性：硬编码 MVTec AD 数据集的 15 个产品类别名（决定扫描哪些子目录）
    CLSNAMES = [
        # 第 1 行类别：瓶子、电缆、胶囊、地毯、网格
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        # 第 2 行类别：榛子、皮革、金属螺母、药片、螺丝
        'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
        # 第 3 行类别：瓷砖、牙刷、晶体管、木材、拉链
        'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    ]

    # 构造函数：接收数据集根目录，默认相对路径 data/mvtec
    def __init__(self, root='data/mvtec'):
        # 保存数据集根目录，供后续拼接各子目录路径使用
        self.root = root
        # 预先计算输出文件完整路径：<root>/meta.json（用 f-string 拼接）
        self.meta_path = f'{root}/meta.json'

    # 主流程方法：遍历所有类别与阶段，收集样本信息并写出 meta.json
    def run(self):
        # 初始化结果字典：train 和 test 各一个空字典，后面按类别塞入列表
        info = dict(train={}, test={})
        # 异常样本计数器（只统计 test 阶段、anomaly=1 的图片数）
        anomaly_samples = 0
        # 正常样本计数器（只统计 test 阶段、anomaly=0 的图片数）
        normal_samples = 0
        # 第 1 层循环：遍历 15 个产品类别
        for cls_name in self.CLSNAMES:
            # 拼出当前类别的目录路径，如 data/mvtec/bottle
            cls_dir = f'{self.root}/{cls_name}'
            # 第 2 层循环：分别处理训练集和测试集
            for phase in ['train', 'test']:
                # 为当前 (类别, 阶段) 组合创建一个空列表，用于收集样本记录
                cls_info = []
                # 列出当前阶段下的所有子文件夹名（即缺陷类型，如 good/broken_large）
                species = os.listdir(f'{cls_dir}/{phase}')
                # 第 3 层循环：遍历每个缺陷类型子文件夹
                for specie in species:
                    # 判断该子文件夹是否为异常：文件夹名不是 good 即视为异常
                    is_abnormal = True if specie not in ['good'] else False
                    # 列出该缺陷类型文件夹下的所有图片文件名
                    img_names = os.listdir(f'{cls_dir}/{phase}/{specie}')
                    # 只有异常样本才去读 ground_truth 下的掩码目录；正常样本置为 None（三元表达式惰性求值，避免访问不存在的目录）
                    mask_names = os.listdir(f'{cls_dir}/ground_truth/{specie}') if is_abnormal else None
                    # 对图片名排序：保证顺序稳定，以便与掩码名按下标一一对应
                    img_names.sort()
                    # 若掩码名列表存在则排序（条件表达式执行副作用，返回值被丢弃）
                    mask_names.sort() if mask_names is not None else None
                    # 第 4 层循环：逐张图片生成一条样本记录，idx 用于配对掩码
                    for idx, img_name in enumerate(img_names):
                        # 组装单条样本的字典信息
                        info_img = dict(
                            # 图片路径：相对 root 的路径，不含根目录前缀
                            img_path=f'{cls_name}/{phase}/{specie}/{img_name}',
                            # 掩码路径：异常样本取对应下标的掩码文件名；正常样本填空字符串
                            mask_path=f'{cls_name}/ground_truth/{specie}/{mask_names[idx]}' if is_abnormal else '',
                            # 记录产品类别名
                            cls_name=cls_name,
                            # 记录缺陷类型名（good 表示正常）
                            specie_name=specie,
                            # 记录是否异常：1 异常，0 正常
                            anomaly=1 if is_abnormal else 0,
                        )
                        # 把单条样本记录追加到当前 (类别, 阶段) 的列表中
                        cls_info.append(info_img)
                        # 仅在 test 阶段才做样本计数（train 不统计）
                        if phase == 'test':
                            # 若为异常样本，异常计数器 +1
                            if is_abnormal:
                                anomaly_samples = anomaly_samples + 1
                            # 否则正常样本计数器 +1
                            else:
                                normal_samples = normal_samples + 1
                # 当前 (类别, 阶段) 处理完毕，把列表挂到 info[phase][cls_name] 上
                info[phase][cls_name] = cls_info
        # 以写模式打开 meta.json（注意：不会自动创建父目录）
        with open(self.meta_path, 'w') as f:
            # 将 info 序列化为 4 空格缩进的 JSON 字符串，末尾补换行后写入文件
            f.write(json.dumps(info, indent=4) + "\n")
        # 打印测试集中正常/异常样本总数，便于快速核对
        print('normal_samples', normal_samples, 'anomaly_samples', anomaly_samples)
        # 调试残留的无用赋值（可删除）
        x = 1
# 仅当本文件被直接运行时才执行下面的入口代码；被 import 时不执行
if __name__ == '__main__':
    # 原注释：修改数据路径来源
    # 旧路径示例（已注释掉）：直接写死绝对路径，可移植性差
    # runner = MVTecSolver(root='/root/data/xcr3/datasets/mvtec_anomaly_detection')
    # 实例化求解器：用 os.path.expanduser 把 ~ 展开为当前用户 home 目录，更可移植
    runner = MVTecSolver(
    # 传入展开后的数据集根目录路径（跨行书写）
    root=os.path.expanduser(
        # 用 ~ 表示 home 目录的相对路径写法
        '~/research/datasets/processed/MRAD/MVTec'
    )
)
    # 调用 run() 开始扫描并生成 meta.json
    runner.run()