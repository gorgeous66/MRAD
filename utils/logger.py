# 导入 Python 标准日志库，用于创建 logger、handler、formatter
import logging
# 导入 os，用于路径拼接与目录存在性判断/创建
import os

# 定义日志工厂函数：给定保存目录，返回一个同时写文件+打印控制台的 logger
def get_logger(save_path):
    # 若保存目录不存在，则递归创建（含多级父目录）
    if not os.path.exists(save_path):
        # 创建目录（不带 exist_ok，靠上一行判断避免已存在报错；单进程下可用）
        os.makedirs(save_path)

    # 拼出日志文件完整路径：<save_path>/log.txt
    txt_path = os.path.join(save_path, 'log.txt')
    # 原注释：logger（标记下面开始配置 logger）
    # logger
    # 获取 root logger（无参调用返回根 logger，logging 体系中唯一）
    root_logger = logging.getLogger()
    # 遍历 root logger 当前所有 handler 的副本（[:] 切片复制，避免边遍历边删除漏掉元素）
    for handler in root_logger.handlers[:]:
        # 从 root logger 移除该 handler，防止历史 handler 造成日志重复
        root_logger.removeHandler(handler)
    # 把 root logger 的级别设为 WARNING（低于 WARNING 的消息不会被 root 直接处理）
    root_logger.setLevel(logging.WARNING)
    # 获取名为 'test' 的 logger（名字固定；同名 logger 全局唯一，多次调用返回同一对象）
    logger = logging.getLogger('test')
    # 构造格式化器：时间(毫秒3位) - 级别: 消息，日期格式为 年-月-日 时:分:秒
    formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
                                    datefmt='%y-%m-%d %H:%M:%S')
    # 设置 'test' logger 的级别为 INFO（INFO 及以上才会被处理）
    logger.setLevel(logging.INFO)
    # 创建文件 handler，追加模式写入 log.txt（多次运行日志累积，不覆盖）
    file_handler = logging.FileHandler(txt_path, mode='a')
    # 给文件 handler 绑定上面定义的格式化器
    file_handler.setFormatter(formatter)
    # 把文件 handler 挂到 'test' logger 上
    logger.addHandler(file_handler)
    # 创建控制台 handler（默认输出到 stderr）
    console_handler = logging.StreamHandler()
    # 给控制台 handler 绑定同一个格式化器
    console_handler.setFormatter(formatter)
    # 把控制台 handler 挂到 'test' logger 上
    logger.addHandler(console_handler)
    # 返回配置好的 logger，供调用方 logger.info(...) 使用
    return logger