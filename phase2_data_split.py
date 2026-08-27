import os
import sys
import logging
import yaml
import argparse
import torch
from torch.utils.data import DataLoader

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.data_splitter import DataSplitter
    from data_loader.video_dataset import VideoDataset, collate_fn

    print("模块导入成功！")
except ImportError as e:
    print(f"导入错误: {e}")
    sys.exit(1)


def setup_logging():
    """设置日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'phase2_preparation.log'), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_data_loader(dataloader, num_batches=2):
    """测试数据加载器"""
    logger = logging.getLogger(__name__)
    logger.info("测试数据加载器...")

    for i, (videos, labels, paths) in enumerate(dataloader):
        if i >= num_batches:
            break

        logger.info(f"批次 {i + 1}:")
        logger.info(f"  视频维度: {videos.shape}")  # [B, T, C, H, W]
        logger.info(f"  标签: {labels.tolist()}")
        logger.info(f"  样本数量: {len(paths)}")

        # 检查数据范围
        logger.info(f"  视频值范围: [{videos.min():.3f}, {videos.max():.3f}]")
        logger.info(f"  标签分布: 真实 {torch.sum(labels == 0).item()}, 伪造 {torch.sum(labels == 1).item()}")


def main():
    parser = argparse.ArgumentParser(description='阶段2：数据划分与模型训练准备')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--balanced_dir', type=str, default='data/processed/balanced_fixed')
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    # 设置日志
    logger = setup_logging()
    logger.info("开始阶段2：数据划分与训练准备...")

    # 加载配置
    config = load_config(args.config)

    # 设置路径
    balanced_dir = args.balanced_dir
    real_dir = os.path.join(balanced_dir, 'real')
    fake_dir = os.path.join(balanced_dir, 'fake')
    splits_dir = os.path.join(config['data']['processed_data_path'], 'splits')

    # 步骤1：数据划分
    logger.info("步骤1: 创建数据划分...")
    splitter = DataSplitter(config)
    split_dirs = splitter.create_splits(real_dir, fake_dir, splits_dir)

    # 步骤2：创建数据加载器
    logger.info("步骤2: 创建数据加载器...")

    # 训练集
    train_dataset = VideoDataset(
        data_dir=splits_dir,
        split='train',
        max_frames=16,
        frame_size=224
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Windows下设为0避免多进程问题
    )

    # 验证集
    val_dataset = VideoDataset(
        data_dir=splits_dir,
        split='val',
        max_frames=16,
        frame_size=224
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # 步骤3：测试数据加载器
    logger.info("步骤3: 测试数据加载...")
    test_data_loader(train_loader, num_batches=2)
    test_data_loader(val_loader, num_batches=1)

    logger.info("阶段2完成！")
    logger.info(f"数据划分保存到: {splits_dir}")
    logger.info(f"训练集: {len(train_dataset)} 个样本")
    logger.info(f"验证集: {len(val_dataset)} 个样本")

    # 保存数据加载器信息供阶段3使用
    data_info = {
        'splits_dir': splits_dir,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'batch_size': args.batch_size
    }

    import json
    info_path = os.path.join(splits_dir, 'data_info.json')
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(data_info, f, indent=2)

    logger.info(f"数据信息保存到: {info_path}")


if __name__ == "__main__":
    main()