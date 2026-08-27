# run_phase5_noisy_fixed_final.py

import os
import sys
import logging
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score
import traceback
import argparse
import numpy as np
import json
from datetime import datetime

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.video_dataset import VideoDataset
    from utils.memory_manager import MemoryManager
    from models.baseline_models import RGBOnlyModel

    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


# ========== 简单但有效的collate_fn ==========
def simple_collate_fn(batch):
    """简单但有效的collate_fn，避免复杂逻辑"""
    valid_batch = []
    for video, label, path in batch:
        if video is not None and video.shape[0] > 0:
            valid_batch.append((video, label, path))

    if len(valid_batch) == 0:
        return torch.zeros(0, 8, 3, 224, 224), torch.zeros(0, dtype=torch.long), []

    videos, labels, paths = zip(*valid_batch)
    max_frames = max(video.shape[0] for video in videos)

    padded_videos = []
    for video in videos:
        current_frames = video.shape[0]

        if current_frames < max_frames:
            padding_needed = max_frames - current_frames
            if padding_needed > 0:
                last_frame = video[-1:]  # 形状: [1, C, H, W]
                padding = last_frame.repeat(padding_needed, 1, 1, 1)
                padded_video = torch.cat([video, padding], dim=0)
            else:
                padded_video = video
        else:
            padded_video = video

        padded_videos.append(padded_video)

    video_tensor = torch.stack(padded_videos)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    return video_tensor, label_tensor, list(paths)


# ========== 修正的噪声增强模块 ==========
class CorrectNoiseAugmentation:
    """正确处理标准化数据的噪声增强"""

    def __init__(self, prob=0.5):
        self.prob = prob
        self.imagenet_mean = torch.tensor([0.485, 0.456, 0.406])
        self.imagenet_std = torch.tensor([0.229, 0.224, 0.225])

    def apply(self, videos):
        if np.random.random() > self.prob:
            return videos

        device = videos.device
        mean = self.imagenet_mean.view(1, 1, 3, 1, 1).to(device)
        std = self.imagenet_std.view(1, 1, 3, 1, 1).to(device)

        try:
            # 1. 逆标准化到[0,1]范围
            videos_denormalized = videos * std + mean
            videos_denormalized = torch.clamp(videos_denormalized, 0, 1)

            # 2. 应用噪声
            noisy_videos = self._apply_noise_to_batch(videos_denormalized)

            # 3. 重新标准化
            noisy_videos_normalized = (noisy_videos - mean) / std

            return noisy_videos_normalized
        except Exception as e:
            print(f"噪声增强失败: {e}")
            return videos

    def _apply_noise_to_batch(self, videos):
        batch_size = videos.shape[0]
        noisy_videos = videos.clone()

        for i in range(batch_size):
            noise_type = np.random.choice(['gaussian', 'salt_pepper', 'contrast'])

            if noise_type == 'gaussian':
                noisy_videos[i] = self._add_gaussian_noise(videos[i])
            elif noise_type == 'salt_pepper':
                noisy_videos[i] = self._add_salt_pepper_noise(videos[i])
            else:
                noisy_videos[i] = self._adjust_contrast(videos[i])

        return noisy_videos

    def _add_gaussian_noise(self, video):
        std = np.random.choice([0.01, 0.02, 0.03])
        noise = torch.randn_like(video) * std
        noisy_video = video + noise
        return torch.clamp(noisy_video, 0, 1)

    def _add_salt_pepper_noise(self, video):
        amount = np.random.choice([0.01, 0.02, 0.03])
        noisy_video = video.clone()

        pepper_mask = torch.rand_like(video) < (amount / 2)
        salt_mask = torch.rand_like(video) < (amount / 2)

        noisy_video[pepper_mask] = 0.0
        noisy_video[salt_mask] = 1.0

        return noisy_video

    def _adjust_contrast(self, video):
        factor = np.random.choice([-0.1, 0.1, 0.2])
        mean = video.mean(dim=(1, 2, 3), keepdim=True)
        adjusted = mean + (1.0 + factor) * (video - mean)
        return torch.clamp(adjusted, 0, 1)


class NoisyVideoDatasetFixed(VideoDataset):
    """带噪声增强的视频数据集（修正版）"""

    def __init__(self, data_dir, split='train', max_frames=8, frame_size=224,
                 noise_augment=False, noise_prob=0.5):
        super().__init__(data_dir, split, max_frames, frame_size)

        self.noise_augment = noise_augment and (split == 'train')
        self.noise_prob = noise_prob

        if self.noise_augment:
            self.noise_augmentor = CorrectNoiseAugmentation(prob=noise_prob)

    def __getitem__(self, idx):
        video, label, path = super().__getitem__(idx)

        if self.noise_augment and np.random.random() < self.noise_prob:
            try:
                video_batch = video.unsqueeze(0)
                noisy_video_batch = self.noise_augmentor.apply(video_batch)
                video = noisy_video_batch.squeeze(0)
            except Exception as e:
                print(f"噪声增强失败 {path}: {e}")

        return video, label, path


# ========== 完整的训练器类 ==========
class CompleteNoisyTrainer:
    """完整的训练器类，包含所有必要组件"""

    def __init__(self, model, train_loader, val_loader, config,
                 model_name='model', use_noise=False, noise_prob=0.5):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.model_name = model_name
        self.use_noise = use_noise
        self.noise_prob = noise_prob

        # 初始化指标
        self.best_val_acc = 0.0
        self.best_val_recall = 0.0  # 修复：添加这个属性
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

        # 设备设置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 噪声增强器
        if use_noise:
            self.noise_augmentor = CorrectNoiseAugmentation(prob=noise_prob)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-4)
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=2, factor=0.5
        )

        # 损失函数
        class_weights = config.get('class_weights', [1.0, 1.0])
        class_weights_tensor = torch.tensor(class_weights).to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

        # 日志
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"训练器初始化完成，使用设备: {self.device}")
        if use_noise:
            self.logger.info(f"启用噪声增强，概率: {noise_prob}")

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.config["epochs"]} 训练')

        for batch_idx, (videos, labels, paths) in enumerate(pbar):
            if videos.shape[0] == 0:
                continue

            videos = videos.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # 应用噪声增强
            if self.use_noise:
                videos = self.noise_augmentor.apply(videos)

            self.optimizer.zero_grad()

            # 前向传播
            outputs = self.model(videos)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计指标
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 更新进度条
            avg_loss = running_loss / (batch_idx + 1)
            aug_type = '噪声增强' if self.use_noise else '无增强'
            pbar.set_postfix({'Loss': f'{loss.item():.4f}',
                              'Avg Loss': f'{avg_loss:.4f}',
                              'Aug': aug_type})

        # 计算训练指标
        epoch_loss = running_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0
        epoch_acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0) if len(all_labels) > 0 else 0
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0) if len(
            all_labels) > 0 else 0

        self.train_losses.append(epoch_loss)
        self.logger.info(
            f'训练轮次 {epoch + 1}: 损失: {epoch_loss:.4f}, 准确率: {epoch_acc:.4f}, 召回率: {epoch_recall:.4f}')

        return epoch_loss, epoch_acc, epoch_f1, epoch_recall

    def validate(self, epoch):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1}/{self.config["epochs"]} 验证')

        with torch.no_grad():
            for videos, labels, paths in pbar:
                if videos.shape[0] == 0:
                    continue

                videos = videos.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                pbar.set_postfix({'Val Loss': f'{loss.item():.4f}'})

        # 计算验证指标
        epoch_loss = running_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0
        epoch_acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0) if len(all_labels) > 0 else 0
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0) if len(
            all_labels) > 0 else 0

        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(epoch_acc)
        self.scheduler.step(epoch_loss)

        # 更新最佳指标
        if epoch_acc > self.best_val_acc:
            self.best_val_acc = epoch_acc
            self.save_checkpoint(epoch, is_best=True)

        if epoch_recall > self.best_val_recall:
            self.best_val_recall = epoch_recall

        if epoch_loss < self.best_val_loss:
            self.best_val_loss = epoch_loss

        self.logger.info(
            f'验证轮次 {epoch + 1}: 损失: {epoch_loss:.4f}, 准确率: {epoch_acc:.4f}, 召回率: {epoch_recall:.4f}')

        return epoch_loss, epoch_acc, epoch_f1, epoch_recall

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint_dir = "checkpoints/phase5_complete_fixed"
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_recall': self.best_val_recall,  # 现在这个属性存在了
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'model_name': self.model_name,
            'use_noise': self.use_noise,
            'noise_prob': self.noise_prob if self.use_noise else 0,
            'config': self.config
        }

        # 保存断点
        breakpoint_path = os.path.join(checkpoint_dir, f'{self.model_name}_epoch_{epoch + 1}.pth')
        torch.save(checkpoint, breakpoint_path, _use_new_zipfile_serialization=False)
        self.logger.info(f"断点已保存: {breakpoint_path}")

        # 保存最佳模型
        if is_best:
            best_path = os.path.join(checkpoint_dir, f'{self.model_name}_best.pth')
            torch.save(checkpoint, best_path, _use_new_zipfile_serialization=False)
            self.logger.info(f"最佳模型已保存到: {best_path}")

        return breakpoint_path


def setup_logging():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    log_filename = f'phase5_complete_fixed_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, log_filename), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='完整修复版：阶段5骨干网络替换实验')
    parser.add_argument('--backbone', type=str, default='efficientnet',
                        choices=['resnet18', 'resnet50', 'efficientnet', 'resnet101', 'mobilenet'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--noise_augment', action='store_true', help='启用噪声增强')
    parser.add_argument('--noise_prob', type=float, default=0.5, help='噪声增强概率')
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("🚀 开始完整修复版阶段5训练")
    logger.info(f"骨干网络: {args.backbone}, 批次大小: {args.batch_size}, 轮次: {args.epochs}")
    logger.info(f"噪声增强: {'启用' if args.noise_augment else '禁用'}")
    if args.noise_augment:
        logger.info(f"噪声概率: {args.noise_prob}")

    # 初始化内存管理器
    memory_manager = MemoryManager(max_memory_percent=85, check_interval=20)
    memory_manager.start_monitoring()

    try:
        # 创建数据集
        if args.noise_augment:
            train_dataset = NoisyVideoDatasetFixed(
                data_dir="data/processed/splits",
                split='train',
                max_frames=args.max_frames,
                frame_size=224,
                noise_augment=True,
                noise_prob=args.noise_prob
            )
        else:
            train_dataset = VideoDataset(
                data_dir="data/processed/splits",
                split='train',
                max_frames=args.max_frames,
                frame_size=224
            )

        val_dataset = VideoDataset(
            data_dir="data/processed/splits",
            split='val',
            max_frames=args.max_frames,
            frame_size=224
        )

        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=simple_collate_fn,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=simple_collate_fn,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        # 创建模型
        model = RGBOnlyModel(
            num_classes=2,
            pretrained=True,
            backbone=args.backbone
        )

        model_name = f'backbone_{args.backbone}_complete'

        # 训练配置
        train_config = {
            'learning_rate': args.lr,
            'weight_decay': 1e-4,
            'class_weights': [1.0, 1.0],
            'epochs': args.epochs,
            'backbone': args.backbone
        }

        # 创建训练器
        trainer = CompleteNoisyTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=train_config,
            model_name=model_name,
            use_noise=args.noise_augment,
            noise_prob=args.noise_prob
        )

        logger.info("开始训练...")

        # 训练循环
        for epoch in range(train_config['epochs']):
            logger.info(f"开始第 {epoch + 1}/{train_config['epochs']} 轮训练")

            # 清理内存
            memory_manager.force_cleanup()

            # 训练
            train_loss, train_acc, train_f1, train_recall = trainer.train_epoch(epoch)

            # 清理内存
            memory_manager.force_cleanup()

            # 验证
            val_loss, val_acc, val_f1, val_recall = trainer.validate(epoch)

            logger.info(f"第 {epoch + 1} 轮完成: "
                        f"训练准确率: {train_acc:.4f}, 训练损失: {train_loss:.4f} | "
                        f"验证准确率: {val_acc:.4f}, 验证损失: {val_loss:.4f}")

            # 清理内存
            memory_manager.force_cleanup()

        logger.info("🎉 训练完成！")
        logger.info(f"最佳验证准确率: {trainer.best_val_acc:.4f}")
        logger.info(f"最佳验证召回率: {trainer.best_val_recall:.4f}")

        # 保存最终模型
        final_dir = "checkpoints/phase5_complete_fixed"
        os.makedirs(final_dir, exist_ok=True)

        final_path = os.path.join(final_dir, f'{model_name}_final.pth')
        torch.save({
            'model_state_dict': trainer.model.state_dict(),
            'config': train_config,
            'best_val_acc': trainer.best_val_acc,
            'best_val_recall': trainer.best_val_recall,
            'backbone': args.backbone,
            'use_noise': args.noise_augment,
            'noise_prob': args.noise_prob if args.noise_augment else 0
        }, final_path)

        logger.info(f"最终模型已保存到: {final_path}")

    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        logger.error(traceback.format_exc())

    finally:
        # 停止内存监控
        memory_manager.stop_monitoring()
        logger.info("内存监控已停止")


if __name__ == "__main__":
    main()