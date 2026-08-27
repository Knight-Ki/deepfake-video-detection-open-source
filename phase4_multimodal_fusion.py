import os
import sys
import logging
import torch
import numpy as np
from datetime import datetime
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from torch.utils.data import DataLoader
import numpy.core.multiarray  # 导入必要的numpy模块

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.multimodal_dataset import CachedMultimodalDataset, multimodal_collate_fn
    from models.multimodal_transformer import SafeMultimodalTransformer
    from utils.memory_manager import MemoryManager
    from tqdm import tqdm

    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


def setup_logging():
    """设置日志，同时输出到控制台和指定路径文件"""
    # 日志保存路径
    log_dir = r'E:\python project\deepfake-video-detection\logs'
    os.makedirs(log_dir, exist_ok=True)  # 确保目录存在

    # 日志文件名（含脚本标识+时间戳）
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f'multimodal_training_{current_time}.log')

    # 配置日志器
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # 清除已有处理器，避免重复输出
    if logger.hasHandlers():
        logger.handlers.clear()

    # 日志格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器（UTF-8编码支持中文）
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"日志文件已保存至: {log_file}")
    return logger


class SimpleMultimodalTrainer:
    """简化的多模态训练器（修复断点恢复功能）"""

    def __init__(self, model, train_loader, val_loader, config, resume_from_checkpoint=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logging.getLogger(__name__)

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.logger.info(f"使用设备: {self.device}")

        # 损失函数和优化器
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4)  # 补充权重衰减配置
        )

        # 训练状态初始化
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.start_epoch = 0  # 起始epoch（断点恢复时更新）

        # 加载断点（如果指定）
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            self._load_checkpoint(resume_from_checkpoint)
        elif resume_from_checkpoint:
            self.logger.warning(f"指定的断点文件不存在: {resume_from_checkpoint}，将从头开始训练")

    def _load_checkpoint(self, checkpoint_path):
        """加载断点文件，修复PyTorch 2.6+的weights_only限制"""
        self.logger.info(f"📤 正在加载断点: {checkpoint_path}")

        # 方案1：信任该断点文件，禁用weights_only（推荐，因为是自己训练的文件）
        # 同时添加numpy全局变量到信任列表
        try:
            # 允许list numpy相关全局变量（解决Unsupported global报错）
            torch.serialization.add_safe_globals([numpy.core.multiarray.scalar])

            # 禁用weights_only，加载完整检查点（包含模型、优化器、训练状态）
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False  # 关键修复：禁用安全检查（自己的文件可信任）
            )
        except Exception as e:
            self.logger.error(f"加载断点失败，尝试备选方案: {e}")
            # 方案2：仅加载模型参数（如果方案1失败，仅恢复模型权重，训练状态重置）
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=True  # 仅加载模型权重，安全模式
            )
            # 仅恢复模型参数，其他状态使用默认值
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.logger.warning("⚠️  仅成功加载模型权重，训练状态（epoch、损失记录）已重置")
            return

        # 恢复模型参数
        self.model.load_state_dict(checkpoint['model_state_dict'])
        # 恢复优化器状态
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # 恢复训练状态
        self.start_epoch = checkpoint['epoch'] + 1  # 从下一个epoch开始
        self.best_val_acc = checkpoint['best_val_acc']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']

        # 调整优化器学习率（保持与配置一致）
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.config.get('learning_rate', 1e-4)
            param_group['weight_decay'] = self.config.get('weight_decay', 1e-4)

        self.logger.info(f"✅ 断点加载成功！")
        self.logger.info(f"  - 上次训练到第 {checkpoint['epoch'] + 1} 轮（0-based）")
        self.logger.info(f"  - 最佳验证准确率: {self.best_val_acc:.4f}")
        self.logger.info(f"  - 已训练损失记录数: {len(self.train_losses)}")

    def save_checkpoint(self, epoch):
        """保存检查点（包含模型、优化器和训练状态）"""
        checkpoint = {
            'epoch': epoch,  # 当前epoch（0-based）
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config  # 保存配置，便于后续恢复
        }

        # 创建检查点目录
        checkpoint_dir = 'checkpoints'
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, 'multimodal_best.pth')

        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f'💾 模型已保存: {checkpoint_path}')

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, (rgb_batch, flow_batch, labels, paths) in enumerate(pbar):
            rgb_batch = rgb_batch.to(self.device)
            flow_batch = flow_batch.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(rgb_batch, flow_batch)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{running_loss / (batch_idx + 1):.4f}'
            })

        # 计算指标
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        self.train_losses.append(epoch_loss)

        self.logger.info(f'Train Epoch {epoch + 1}: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')
        self.logger.info(f'  Precision: {epoch_precision:.4f}, Recall: {epoch_recall:.4f}, F1: {epoch_f1:.4f}')

        return epoch_loss, epoch_acc, epoch_f1, epoch_recall

    def validate(self, epoch):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')
            for rgb_batch, flow_batch, labels, paths in pbar:
                rgb_batch = rgb_batch.to(self.device)
                flow_batch = flow_batch.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(rgb_batch, flow_batch)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 计算指标
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        self.val_losses.append(epoch_loss)

        # 各类别指标
        precision_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
        recall_class = recall_score(all_labels, all_preds, average=None, zero_division=0)

        self.logger.info(f'Val Epoch {epoch + 1}: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')
        self.logger.info(f'  Precision: {epoch_precision:.4f}, Recall: {epoch_recall:.4f}, F1: {epoch_f1:.4f}')
        self.logger.info(f'  真实视频: Precision={precision_class[0]:.4f}, Recall={recall_class[0]:.4f}')
        self.logger.info(f'  伪造视频: Precision={precision_class[1]:.4f}, Recall={recall_class[1]:.4f}')

        # 保存最佳模型
        if epoch_acc > self.best_val_acc:
            self.best_val_acc = epoch_acc
            self.save_checkpoint(epoch)
            self.logger.info(f'🎯 新的最佳模型! 验证准确率: {self.best_val_acc:.4f}')

        return epoch_loss, epoch_acc, epoch_f1, epoch_recall


def main():
    # 导入argparse（修复之前遗漏的导入）
    import argparse
    # 添加命令行参数：支持指定断点文件
    parser = argparse.ArgumentParser(description='多模态训练（支持断点恢复）')
    parser.add_argument('--resume', type=str, default=None, help='断点文件路径（默认：None，从头训练）')
    args = parser.parse_args()

    logger = setup_logging()
    if args.resume:
        logger.info("🚀 开始实时光流多模态训练（断点恢复模式）")
        logger.info(f"指定断点文件: {args.resume}")
        logger.info("⚠️  已启用信任模式加载断点（自己训练的文件可安全使用）")
    else:
        logger.info("🚀 开始实时光流多模态训练（从头训练模式）")

    # 初始化内存管理器
    memory_manager = MemoryManager(max_memory_percent=85)
    memory_manager.start_monitoring()

    try:
        # 创建数据集
        train_dataset = CachedMultimodalDataset(
            data_dir='data/processed/splits',
            split='train',
            max_frames=8,
            frame_size=224,
            use_flow=True
        )

        val_dataset = CachedMultimodalDataset(
            data_dir='data/processed/splits',
            split='val',
            max_frames=8,
            frame_size=224,
            use_flow=True
        )

        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=True,
            collate_fn=multimodal_collate_fn,
            num_workers=0
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=2,
            shuffle=False,
            collate_fn=multimodal_collate_fn,
            num_workers=0
        )

        # 创建模型
        model = SafeMultimodalTransformer(
            num_classes=2,
            pretrained=True,
            appearance_dim=256,
            motion_dim=256,
            transformer_dim=128,
            num_heads=4,
            num_layers=2
        )

        # 训练配置
        train_config = {
            'learning_rate': 5e-5,
            'weight_decay': 1e-4,
            'epochs': 10
        }

        # 创建训练器（传入断点路径）
        trainer = SimpleMultimodalTrainer(
            model, train_loader, val_loader, train_config,
            resume_from_checkpoint=args.resume
        )

        logger.info(f"开始多模态训练... 总epochs: {train_config['epochs']}, 起始epoch: {trainer.start_epoch + 1}")

        # 训练循环（从start_epoch开始）
        for epoch in range(trainer.start_epoch, train_config['epochs']):
            logger.info(f"\n===== 开始第 {epoch + 1}/{train_config['epochs']} 轮训练 =====")

            memory_manager.force_cleanup()
            train_loss, train_acc, train_f1, train_recall = trainer.train_epoch(epoch)

            memory_manager.force_cleanup()
            val_loss, val_acc, val_f1, val_recall = trainer.validate(epoch)

            logger.info(
                f"===== 第 {epoch + 1} 轮完成 ====="
                f"\nTrain: Acc: {train_acc:.4f}, F1: {train_f1:.4f}, Recall: {train_recall:.4f}"
                f"\nVal:   Acc: {val_acc:.4f}, F1: {val_f1:.4f}, Recall: {val_recall:.4f}"
            )
            memory_manager.force_cleanup()

        logger.info(f"🎉 多模态训练完成！最佳验证准确率: {trainer.best_val_acc:.4f}")

    except Exception as e:
        logger.error(f"训练失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        memory_manager.emergency_cleanup()
    finally:
        memory_manager.stop_monitoring()


if __name__ == "__main__":
    main()