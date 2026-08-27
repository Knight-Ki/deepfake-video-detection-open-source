import os
import sys
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import recall_score, accuracy_score, f1_score
import traceback
import yaml
import argparse
import numpy as np

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# 修复导入逻辑
try:
    from data_loader.video_dataset import VideoDataset, collate_fn
    from training.trainer import ModelTrainer
    from utils.memory_manager import MemoryManager

    # 导入单模态模型
    from models.baseline_models import SimpleCNNBaseline, AppearanceBaseline

    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    print("尝试调试导入...")
    print(f"Python路径: {sys.path}")
    print("检查关键文件是否存在:")
    files_to_check = [
        'src/data_loader/video_dataset.py',
        'src/utils/memory_manager.py',
        'src/models/baseline_models.py',
        'src/training/trainer.py'
    ]
    for file in files_to_check:
        full_path = os.path.join(current_dir, file)
        exists = os.path.exists(full_path)
        print(f"  {file}: {'存在' if exists else '不存在'}")
    sys.exit(1)


# ========== 修复的噪声增强模块 ==========
class SimpleNoiseAugmentation:
    """简单噪声增强类（仅包含基本且稳定的噪声）"""

    def __init__(self, prob=0.5):
        """
        初始化简单噪声增强器

        Args:
            prob: 应用噪声的概率
        """
        self.prob = prob

    def apply(self, videos):
        """
        对视频批次应用简单噪声

        Args:
            videos: 视频张量 [B, T, C, H, W] 或 [T, C, H, W]，假设值在[0,1]范围内

        Returns:
            添加噪声后的视频
        """
        if np.random.random() > self.prob:
            return videos

        # 确保视频值在有效范围内 [0, 1]
        videos = torch.clamp(videos, 0, 1)

        # 随机选择噪声类型
        noise_type = np.random.choice(['gaussian', 'salt_pepper', 'contrast'])

        # 检查维度
        if videos.dim() == 4:  # [T, C, H, W] - 单个视频
            if noise_type == 'gaussian':
                std = np.random.choice([0.01, 0.02, 0.03])
                noisy_videos = self.add_gaussian_noise_single(videos, std)
            elif noise_type == 'salt_pepper':
                amount = np.random.choice([0.01, 0.02, 0.03])
                noisy_videos = self.add_salt_pepper_noise_single(videos, amount)
            else:  # contrast
                factor = np.random.choice([-0.1, 0.1, 0.2])
                noisy_videos = self.adjust_contrast_single(videos, factor)
        elif videos.dim() == 5:  # [B, T, C, H, W] - 批次视频
            noisy_videos = videos.clone()
            batch_size = videos.size(0)

            for i in range(batch_size):
                if noise_type == 'gaussian':
                    std = np.random.choice([0.01, 0.02, 0.03])
                    noisy_videos[i] = self.add_gaussian_noise_single(videos[i], std)
                elif noise_type == 'salt_pepper':
                    amount = np.random.choice([0.01, 0.02, 0.03])
                    noisy_videos[i] = self.add_salt_pepper_noise_single(videos[i], amount)
                else:  # contrast
                    factor = np.random.choice([-0.1, 0.1, 0.2])
                    noisy_videos[i] = self.adjust_contrast_single(videos[i], factor)
        else:
            # 未知维度，返回原视频
            return videos

        return noisy_videos

    def add_gaussian_noise_single(self, video, std):
        """添加高斯噪声到单个视频"""
        noise = torch.randn_like(video) * std
        noisy_video = video + noise
        return torch.clamp(noisy_video, 0, 1)

    def add_salt_pepper_noise_single(self, video, amount):
        """添加椒盐噪声到单个视频"""
        noisy_video = video.clone()

        # 获取视频维度
        if video.dim() == 4:  # [T, C, H, W]
            T, C, H, W = video.shape

            # 生成盐噪声掩码
            salt_mask = torch.rand(T, C, H, W) < amount / 2
            noisy_video[salt_mask] = 1.0

            # 生成椒噪声掩码
            pepper_mask = torch.rand(T, C, H, W) < amount / 2
            noisy_video[pepper_mask] = 0.0
        else:
            # 如果维度不对，返回原视频
            return video

        return noisy_video

    def adjust_contrast_single(self, video, factor):
        """调整单个视频的对比度"""
        # 计算每帧的均值
        if video.dim() == 4:  # [T, C, H, W]
            mean = video.mean(dim=(1, 2, 3), keepdim=True)
        else:
            mean = video.mean(dim=(1, 2), keepdim=True)

        # 调整对比度
        adjusted_video = mean + (1.0 + factor) * (video - mean)

        return torch.clamp(adjusted_video, 0, 1)


class NoisyVideoDataset(VideoDataset):
    """带噪声增强的视频数据集"""

    def __init__(self, data_dir, split, max_frames=8, frame_size=224,
                 noise_augment=False, noise_prob=0.5, debug=False):
        """
        初始化带噪声的数据集

        Args:
            noise_augment: 是否启用噪声增强
            noise_prob: 应用噪声增强的概率
            debug: 调试模式
        """
        super().__init__(data_dir, split, max_frames, frame_size)
        self.noise_augment = noise_augment and (split == 'train')  # 只在训练时增强
        self.noise_prob = noise_prob
        self.debug = debug

        if self.noise_augment:
            # 使用简单的噪声增强器
            self.noise_augmentor = SimpleNoiseAugmentation(prob=noise_prob)

    def __getitem__(self, idx):
        """获取带噪声增强的数据项"""
        videos, labels, paths = super().__getitem__(idx)

        # 调试信息
        if self.debug:
            print(
                f"Debug - idx: {idx}, video shape: {videos.shape}, dim: {videos.dim()}, min: {videos.min():.4f}, max: {videos.max():.4f}")

        # 确保视频值在[0,1]范围内
        videos = torch.clamp(videos, 0, 1)

        # 应用噪声增强
        if self.noise_augment and np.random.random() < self.noise_prob:
            try:
                videos = self.noise_augmentor.apply(videos)
            except Exception as e:
                if self.debug:
                    print(f"Noise augmentation error: {e}, shape: {videos.shape}")
                # 如果噪声增强失败，使用原始视频

        return videos, labels, paths


# ========== 带噪声的训练器 ==========
class SingleModalNoisyTrainer(ModelTrainer):
    def __init__(self, model, train_loader, val_loader, train_config,
                 model_name='single_modal_RGB', use_mixup=False, use_cutmix=False):
        super().__init__(model, train_loader, val_loader, train_config)

        # 设置模型名称用于保存
        self.model_name = model_name

        # 自动检测GPU并移动模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.logger.info(f"模型已移至设备: {self.device}")

        # GPU时启用混合精度训练
        if torch.cuda.is_available():
            # 尝试使用新版API，如果失败则使用旧版
            try:
                self.scaler = torch.amp.GradScaler('cuda')
            except AttributeError:
                self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # 数据增强技术
        self.use_mixup = use_mixup
        self.use_cutmix = use_cutmix
        self.alpha = 0.2  # MixUp/CutMix的alpha参数

        if use_mixup:
            self.logger.info("启用MixUp数据增强")
        if use_cutmix:
            self.logger.info("启用CutMix数据增强")

    def mixup_data(self, x, y):
        """MixUp数据增强"""
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        index = torch.randperm(batch_size).to(self.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]

        return mixed_x, y_a, y_b, lam

    def cutmix_data(self, x, y):
        """CutMix数据增强"""
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        index = torch.randperm(batch_size).to(self.device)

        # 生成裁剪边界框
        bbx1, bby1, bbx2, bby2 = self.rand_bbox(x.size(), lam)
        x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

        # 调整lambda以匹配裁剪区域的比例
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))

        y_a, y_b = y, y[index]

        return x, y_a, y_b, lam

    def rand_bbox(self, size, lam):
        """生成随机边界框"""
        W = size[-1]
        H = size[-2]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # 统一
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """MixUp损失计算"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, (videos, labels, paths) in enumerate(pbar):
            videos = videos.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # 确保视频值在[0,1]范围内
            videos = torch.clamp(videos, 0, 1)

            self.optimizer.zero_grad()

            # 应用MixUp或CutMix
            if self.use_mixup:
                mixed_videos, labels_a, labels_b, lam = self.mixup_data(videos, labels)

                if self.scaler is not None:
                    try:
                        with torch.amp.autocast('cuda'):
                            outputs = self.model(mixed_videos)
                            loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)
                    except:
                        # 回退到旧版API
                        with torch.cuda.amp.autocast():
                            outputs = self.model(mixed_videos)
                            loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)
                else:
                    outputs = self.model(mixed_videos)
                    loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)

            elif self.use_cutmix:
                mixed_videos, labels_a, labels_b, lam = self.cutmix_data(videos, labels)

                if self.scaler is not None:
                    try:
                        with torch.amp.autocast('cuda'):
                            outputs = self.model(mixed_videos)
                            loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)
                    except:
                        # 回退到旧版API
                        with torch.cuda.amp.autocast():
                            outputs = self.model(mixed_videos)
                            loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)
                else:
                    outputs = self.model(mixed_videos)
                    loss = self.mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)

            else:
                # 标准训练
                if self.scaler is not None:
                    try:
                        with torch.amp.autocast('cuda'):
                            outputs = self.model(videos)
                            loss = self.criterion(outputs, labels)
                    except:
                        # 回退到旧版API
                        with torch.cuda.amp.autocast():
                            outputs = self.model(videos)
                            loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(videos)
                    loss = self.criterion(outputs, labels)

            # 反向传播
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # 统计指标
            running_loss += loss.item()

            # 对于MixUp/CutMix，需要特殊处理预测
            if self.use_mixup or self.use_cutmix:
                _, preds = torch.max(outputs, 1)
                # 将预测与真实标签对应
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            else:
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            # 更新进度条
            avg_loss = running_loss / (batch_idx + 1)
            aug_type = 'MixUp' if self.use_mixup else ('CutMix' if self.use_cutmix else 'Noise')
            pbar.set_postfix({'Loss': f'{loss.item():.4f}',
                              'Avg Loss': f'{avg_loss:.4f}',
                              'Aug': aug_type})

        # 计算训练指标
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

        self.train_losses.append(epoch_loss)
        self.logger.info(
            f'Train Epoch {epoch + 1}: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, F1: {epoch_f1:.4f}, Recall: {epoch_recall:.4f}')

        return epoch_loss, epoch_acc, epoch_f1

    def validate(self, epoch):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')

        with torch.no_grad():
            for videos, labels, paths in pbar:
                videos = videos.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # 确保视频值在[0,1]范围内
                videos = torch.clamp(videos, 0, 1)

                # GPU混合精度验证
                if self.scaler is not None:
                    try:
                        with torch.amp.autocast('cuda'):
                            outputs = self.model(videos)
                            loss = self.criterion(outputs, labels)
                    except:
                        # 回退到旧版API
                        with torch.cuda.amp.autocast():
                            outputs = self.model(videos)
                            loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(videos)
                    loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                pbar.set_postfix({'Val Loss': f'{loss.item():.4f}'})

        # 计算验证指标
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(epoch_acc)
        self.scheduler.step(epoch_loss)

        self.logger.info(
            f'Val Epoch {epoch + 1}: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, F1: {epoch_f1:.4f}, Recall: {epoch_recall:.4f}')

        # 保存最佳模型（使用新的命名格式）
        if epoch_acc > self.best_val_acc:
            self.best_val_acc = epoch_acc
            self.best_val_loss = epoch_loss
            self.save_checkpoint(epoch, is_best=True, model_name=f"best_{self.model_name}")

        return epoch_loss, epoch_acc, epoch_f1

    def save_checkpoint(self, epoch, is_best=False, model_name=None):
        """保存检查点，更新命名格式"""
        if model_name is None:
            model_name = self.model_name

        checkpoint_dir = "checkpoints/single_modal_RGB_noisy"
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'model_name': model_name,
            'model_type': 'single_modal_RGB_noisy',
            'use_mixup': self.use_mixup,
            'use_cutmix': self.use_cutmix
        }

        # 保存常规检查点
        checkpoint_path = os.path.join(checkpoint_dir, f'{model_name}_epoch_{epoch + 1}.pth')
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if is_best:
            best_path = os.path.join(checkpoint_dir, f'{model_name}_best.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"最佳模型已保存到: {best_path}")


def setup_logging(log_name='single_modal_RGB_noisy'):
    """设置日志（同时输出到控制台和文件）"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    # 使用新的命名格式
    log_filename = f'phase3_single_modal_RGB_noisy_{log_name}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, log_filename), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='阶段3：单模态RGB模型训练（带噪声增强）')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits')
    parser.add_argument('--model', type=str, default='simple_cnn',
                        choices=['simple_cnn', 'appearance_lstm'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--frame_size', type=int, default=224)
    parser.add_argument('--noise_augment', action='store_true', help='启用噪声增强')
    parser.add_argument('--noise_prob', type=float, default=0.5, help='噪声增强概率')
    parser.add_argument('--mixup', action='store_true', help='启用MixUp增强')
    parser.add_argument('--cutmix', action='store_true', help='启用CutMix增强')
    parser.add_argument('--all_augments', action='store_true', help='启用所有增强')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--simple_noise', action='store_true', help='使用简单噪声增强')
    args = parser.parse_args()

    # 如果指定了all_augments，启用所有增强
    if args.all_augments:
        args.noise_augment = True
        args.mixup = True
        args.cutmix = False  # MixUp和CutMix通常不同时使用

    # 设置日志（包含模型名称）
    logger = setup_logging(args.model)
    logger.info("🚀 开始阶段3：单模态RGB模型训练（带噪声增强版）")
    logger.info(f"使用模型: {args.model}")
    logger.info(f"训练参数: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}")
    logger.info(f"数据处理: max_frames={args.max_frames}, frame_size={args.frame_size}")

    # 增强配置
    logger.info(f"噪声增强: {'启用' if args.noise_augment else '禁用'}")
    if args.noise_augment:
        logger.info(f"噪声概率: {args.noise_prob}")
    logger.info(f"MixUp增强: {'启用' if args.mixup else '禁用'}")
    logger.info(f"CutMix增强: {'启用' if args.cutmix else '禁用'}")

    if args.debug:
        logger.info("调试模式已启用")

    # 初始化内存管理器
    max_memory_percent = 85 if torch.cuda.is_available() else 80
    memory_manager = MemoryManager(max_memory_percent=max_memory_percent, check_interval=20)
    memory_manager.start_monitoring()
    logger.info(f"内存监控已启动，最大使用率限制：{max_memory_percent}%")

    # GPU信息打印
    if torch.cuda.is_available():
        logger.info(f"✅ 检测到GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f}GB")
    else:
        logger.warning("⚠️ 未检测到GPU，将使用CPU训练（速度较慢）")

    try:
        # 加载配置
        config = load_config(args.config)

        # 创建数据集（带噪声增强）
        if args.noise_augment:
            train_dataset = NoisyVideoDataset(
                data_dir=args.splits_dir,
                split='train',
                max_frames=args.max_frames,
                frame_size=args.frame_size,
                noise_augment=True,
                noise_prob=args.noise_prob,
                debug=args.debug
            )
        else:
            train_dataset = VideoDataset(
                data_dir=args.splits_dir,
                split='train',
                max_frames=args.max_frames,
                frame_size=args.frame_size
            )

        val_dataset = VideoDataset(
            data_dir=args.splits_dir,
            split='val',
            max_frames=args.max_frames,
            frame_size=args.frame_size
        )

        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")

        # 创建标准数据加载器（优化num_workers）
        num_workers = 0  # 暂时设为0避免多进程问题
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )

        logger.info("✅ 数据加载器创建完成")

        # 创建单模态模型
        if args.model == 'simple_cnn':
            model = SimpleCNNBaseline(num_classes=2, pretrained=True)
            model_name = 'simple_cnn_RGB_noisy'
        elif args.model == 'appearance_lstm':
            model = AppearanceBaseline(num_classes=2, pretrained=True)
            model_name = 'appearance_lstm_RGB_noisy'
        else:
            raise ValueError(f"不支持的模型: {args.model}")

        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")

        # 训练配置
        train_config = {
            'learning_rate': args.lr if torch.cuda.is_available() else args.lr * 0.5,
            'weight_decay': 1e-4,
            'class_weights': [1.0, 1.0],
            'epochs': args.epochs
        }

        logger.info(f"训练配置: {train_config}")

        # 创建训练器（带噪声增强）
        trainer = SingleModalNoisyTrainer(
            model,
            train_loader,
            val_loader,
            train_config,
            model_name=model_name,
            use_mixup=args.mixup,
            use_cutmix=args.cutmix
        )

        logger.info("开始训练...")

        # 训练循环（带内存保护）
        for epoch in range(train_config['epochs']):
            logger.info(f"开始第 {epoch + 1}/{train_config['epochs']} 轮训练")
            memory_manager.force_cleanup()

            # 训练
            train_loss, train_acc, train_f1 = trainer.train_epoch(epoch)
            memory_manager.force_cleanup()

            # 验证
            val_loss, val_acc, val_f1 = trainer.validate(epoch)

            logger.info(f"第 {epoch + 1} 轮完成: "
                        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            memory_manager.force_cleanup()

        logger.info("🎉 训练完成！")
        logger.info(f"最佳验证准确率: {trainer.best_val_acc:.4f}")
        logger.info(f"最佳验证损失: {trainer.best_val_loss:.4f}")

        # 保存最终模型
        trainer.save_checkpoint(args.epochs - 1, model_name=f"final_{model_name}")
        logger.info(f"最终模型已保存到: checkpoints/single_modal_RGB_noisy/")

    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        logger.error(traceback.format_exc())
        # 紧急清理
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        memory_manager.emergency_cleanup()

    finally:
        # 停止内存监控
        memory_manager.stop_monitoring()
        logger.info("内存监控已停止")


if __name__ == "__main__":
    main()