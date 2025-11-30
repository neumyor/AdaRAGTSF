"""
数据提供器工厂模块

该模块负责根据数据集类型和配置创建相应的数据集和数据加载器。
支持多种时间序列数据集格式，包括ETT系列数据集和自定义数据集。

主要功能：
- 数据集类型映射和选择
- 数据加载器配置和创建
- 统一的数据接口提供

支持的数据集：
- ETTh1/ETTh2: 小时级别的ETT数据集
- ETTm1/ETTm2: 分钟级别的ETT数据集  
- custom: 自定义数据集格式
"""

from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from torch.utils.data import DataLoader

# 数据集类型映射字典
data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
}


def data_provider(args, flag):
    """
    数据提供器函数，创建数据集和数据加载器
    
    参数:
        args: 配置参数对象，包含数据集相关配置
        flag (str): 数据集标识，'train'/'val'/'test'
        
    返回:
        tuple: (data_set, data_loader) 数据集对象和数据加载器
        
    该函数根据配置参数创建相应的数据集实例和数据加载器，
    并根据数据集类型设置合适的加载参数。
    """
    # 根据数据集名称选择对应的数据集类
    Data = data_dict[args.data]
    # 时间编码方式：
    # 0: 离散日历字段（month/day/weekday/hour[/minute]），
    # 1: 连续时间特征（timeF），
    # 2: 原始日历字段（year/month/day/hour[/minute]），用于可视化或需要原始时间的场景
    if getattr(args, 'embed', 'timeF') == 'timeF':
        timeenc = 1
    elif getattr(args, 'embed', '').lower() in ('raw', 'stamp', 'datetime'):
        timeenc = 2
    else:
        timeenc = 0

    # 测试集不打乱顺序，训练集和验证集打乱顺序
    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False  # 不丢弃最后一个不完整的批次
    batch_size = args.batch_size
    freq = args.freq

    # 目前只支持预测任务

    # 支持可选的 channel_limit 参数，默认 -1 表示不限制（使用全部通道）
    channel_limit = getattr(args, 'channel_limit', -1)

    # 创建数据集实例
    data_set = Data(
        args=args,
        root_path=args.root_path,      # 数据根目录
        data_path=args.data_path,      # 数据文件路径
        flag=flag,                     # 数据集类型标识
        size=[args.seq_len, args.label_len, args.pred_len],  # [输入长度, 标签长度, 预测长度]
        features=args.features,        # 特征类型：M/S/MS
        target=args.target,           # 目标变量名
        timeenc=timeenc,              # 时间编码方式
        freq=freq,                    # 时间频率
        seasonal_patterns=None,       # 季节性模式（当前未使用）
        channel_limit=channel_limit   # 限制加载的通道数（-1 表示全部）
    )
    
    print(f'{flag} 数据集大小: {len(data_set)}')
    
    # 创建数据加载器
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )
    
    return data_set, data_loader
