"""
多模态深度学习训练脚本（高精度优化版）- 从已有检查点继续训练，目标≥97%
文件名：run_phase10_high_accuracy.py
"""

import os
import sys
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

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


def compute_metrics(true_labels, pred_labels):
    """计算精度指标 - 高精度版本"""
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    tp = np.sum((true_labels == 1) & (pred_labels == 1))
    tn = np.sum((true_labels == 0) & (pred_labels == 0))
    fp = np.sum((true_labels == 0) & (pred_labels == 1))
    fn = np.sum((true_labels == 1) & (pred_labels == 0))

    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 添加更多指标
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    balanced_accuracy = (recall + specificity) / 2

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'balanced_accuracy': balanced_accuracy,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'confusion_matrix': np.array([[tn, fp], [fn, tp]])
    }


def setup_logging():
    """设置日志"""
    log_dir = r'E:\python project\deepfake-video-detection\logs'
    os.makedirs(log_dir, exist_ok=True)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f'high_accuracy_training_{current_time}.log')

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"🎯 高精度训练日志文件: {log_file}")
    logger.info("目标：验证集精度≥97%")
    return logger


class HighAccuracyTrainer:
    """高精度训练器（目标≥97%）"""

    def __init__(self, model, train_loader, val_loader, config, checkpoint_path):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logging.getLogger(__name__)

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 混合精度训练
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

        self.logger.info(f"使用设备: {self.device}")
        if self.scaler:
            self.logger.info("✅ 启用混合精度训练")

        # 高精度优化损失函数组合
        self.criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.criterion_focal = self.FocalLoss(gamma=2.0, alpha=0.25)

        # 分层学习率优化器
        self.optimizer = self.create_optimizer()

        # 动态学习率调度器 - 兼容旧版本PyTorch
        try:
            # 尝试新版本API
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=8,
                verbose=True,
                min_lr=1e-7
            )
        except TypeError:
            # 使用旧版本API（不支持verbose参数）
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=8,
                min_lr=1e-7
            )
            self.logger.info("使用旧版学习率调度器（无verbose参数）")

        # 加载检查点
        self.start_epoch = 0
        self.best_val_accuracy = 0.0
        self.best_val_f1 = 0.0
        self.best_val_balanced_acc = 0.0
        self.load_checkpoint(checkpoint_path)

        # 训练状态
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []

        # 强化早停机制
        self.patience = config.get('patience', 25)
        self.early_stop_counter = 0
        self.best_epoch = 0

        # 训练历史
        self.training_history = []

        self.logger.info(f"✅ 从检查点加载完成，从第 {self.start_epoch + 1} 轮开始训练")

    class FocalLoss(nn.Module):
        """Focal Loss用于处理类别不平衡"""
        def __init__(self, gamma=2.0, alpha=0.25):
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha

        def forward(self, inputs, targets):
            ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()
            return focal_loss

    def create_optimizer(self):
        """创建分层学习率优化器"""
        # 分离不同层的参数
        backbone_params = []
        transformer_params = []
        classifier_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'transformer' in name or 'fusion' in name:
                transformer_params.append(param)
            else:
                classifier_params.append(param)

        self.logger.info(f"参数分组: Backbone={len(backbone_params)}, "
                        f"Transformer={len(transformer_params)}, "
                        f"Classifier={len(classifier_params)}")

        # 分层学习率
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': self.config['learning_rate'] * 0.1},
            {'params': transformer_params, 'lr': self.config['learning_rate']},
            {'params': classifier_params, 'lr': self.config['learning_rate'] * 2}
        ], weight_decay=self.config['weight_decay'], betas=(0.9, 0.999))

        return optimizer

    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        self.logger.info(f"📤 正在加载检查点: {checkpoint_path}")

        try:
            import numpy.core.multiarray
            torch.serialization.add_safe_globals([numpy.core.multiarray.scalar])

            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False
            )

            # 加载模型参数
            if 'model_state_dict' in checkpoint:
                model_state_dict = checkpoint['model_state_dict']
            else:
                model_state_dict = checkpoint

            # 智能参数匹配
            model_dict = self.model.state_dict()
            pretrained_dict = {}

            for k, v in model_state_dict.items():
                if k in model_dict:
                    if v.shape == model_dict[k].shape:
                        pretrained_dict[k] = v
                    else:
                        self.logger.warning(f"形状不匹配: {k} ({v.shape} vs {model_dict[k].shape})")
                else:
                    # 尝试查找类似的键
                    possible_keys = [key for key in model_dict.keys() if k.split('.')[-1] == key.split('.')[-1]]
                    if possible_keys:
                        for pk in possible_keys:
                            if v.shape == model_dict[pk].shape:
                                pretrained_dict[pk] = v
                                self.logger.info(f"映射参数: {k} -> {pk}")
                                break

            # 更新模型参数
            model_dict.update(pretrained_dict)
            self.model.load_state_dict(model_dict)

            loaded_count = len(pretrained_dict)
            total_count = len(model_dict)

            self.logger.info(f"✅ 成功加载 {loaded_count}/{total_count} 个参数")

            # 加载训练状态
            if 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    self.logger.info("✅ 优化器状态加载成功")
                except:
                    self.logger.warning("⚠️ 优化器状态加载失败，使用新优化器")

            if 'epoch' in checkpoint:
                self.start_epoch = checkpoint['epoch']
                self.logger.info(f"📅 从第 {self.start_epoch + 1} 轮开始")

            # 加载最佳指标
            if 'best_val_acc' in checkpoint:
                self.best_val_accuracy = checkpoint['best_val_acc']
            elif 'best_val_accuracy' in checkpoint:
                self.best_val_accuracy = checkpoint['best_val_accuracy']

            if self.best_val_accuracy > 0:
                self.logger.info(f"🏆 之前最佳精度: {self.best_val_accuracy:.4%}")

            # 调整学习率
            for i, param_group in enumerate(self.optimizer.param_groups):
                if i == 0:  # backbone
                    param_group['lr'] = self.config['learning_rate'] * 0.1
                elif i == 1:  # transformer
                    param_group['lr'] = self.config['learning_rate']
                else:  # classifier
                    param_group['lr'] = self.config['learning_rate'] * 2

        except Exception as e:
            self.logger.error(f"加载检查点失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())

    def compute_combined_loss(self, outputs, labels):
        """组合损失函数"""
        ce_loss = self.criterion_ce(outputs, labels)
        focal_loss = self.criterion_focal(outputs, labels)

        # 动态权重调整
        if self.best_val_accuracy < 0.96:
            return 0.7 * ce_loss + 0.3 * focal_loss
        else:
            return 0.5 * ce_loss + 0.5 * focal_loss

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, (rgb_batch, flow_batch, labels, paths) in enumerate(pbar):
            rgb_batch = rgb_batch.to(self.device)
            flow_batch = flow_batch.to(self.device)
            labels = labels.to(self.device).long()

            # 混合精度训练
            with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                outputs = self.model(rgb_batch, flow_batch)
                loss = self.compute_combined_loss(outputs, labels)

            # 梯度累积
            accumulation_steps = 2
            loss = loss / accumulation_steps

            # 反向传播
            if self.scaler:
                self.scaler.scale(loss).backward()

                if (batch_idx + 1) % accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                loss.backward()

                if (batch_idx + 1) % accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            # 统计
            running_loss += loss.item() * accumulation_steps
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().detach().numpy())

            # 更新进度条
            avg_loss = running_loss / (batch_idx + 1)
            current_lr = self.optimizer.param_groups[0]['lr']

            pbar.set_postfix({
                'Loss': f'{loss.item()*accumulation_steps:.4f}',
                'Avg Loss': f'{avg_loss:.4f}',
                'LR': f'{current_lr:.2e}'
            })

        # 计算训练指标
        epoch_loss = running_loss / len(self.train_loader)
        metrics = compute_metrics(all_labels, all_preds)

        # 添加置信度分析
        confidence_avg = np.mean(all_probs)
        confidence_std = np.std(all_probs)

        self.train_losses.append(epoch_loss)

        self.logger.info(f'Train Epoch {epoch + 1}:')
        self.logger.info(f'  Loss: {epoch_loss:.4f}, Acc: {metrics["accuracy"]:.4%}')
        self.logger.info(f'  F1: {metrics["f1"]:.4%}, Balanced Acc: {metrics["balanced_accuracy"]:.4%}')
        self.logger.info(f'  平均置信度: {confidence_avg:.3f} ± {confidence_std:.3f}')

        return epoch_loss, metrics

    def validate(self, epoch):
        """验证模型 - 高精度验证"""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')
            for rgb_batch, flow_batch, labels, paths in pbar:
                rgb_batch = rgb_batch.to(self.device)
                flow_batch = flow_batch.to(self.device)
                labels = labels.to(self.device).long()

                outputs = self.model(rgb_batch, flow_batch)
                loss = self.compute_combined_loss(outputs, labels)

                running_loss += loss.item()
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        # 计算验证指标
        epoch_loss = running_loss / len(self.val_loader)
        metrics = compute_metrics(all_labels, all_preds)

        # 置信度分析
        confidence_avg = np.mean(all_probs)
        confidence_std = np.std(all_probs)

        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(metrics['accuracy'])
        self.val_f1_scores.append(metrics['f1'])

        # 更新学习率
        self.scheduler.step(metrics['balanced_accuracy'])

        # 记录验证结果
        self.logger.info(f'Val Epoch {epoch + 1}:')
        self.logger.info(f'  Loss: {epoch_loss:.4f}, Acc: {metrics["accuracy"]:.4%}')
        self.logger.info(f'  Precision: {metrics["precision"]:.4%}, Recall: {metrics["recall"]:.4%}')
        self.logger.info(f'  F1: {metrics["f1"]:.4%}, Balanced Acc: {metrics["balanced_accuracy"]:.4%}')
        self.logger.info(f'  Specificity: {metrics["specificity"]:.4%}')
        self.logger.info(f'  平均置信度: {confidence_avg:.3f} ± {confidence_std:.3f}')

        # 保存训练历史
        history_entry = {
            'epoch': epoch,
            'train_loss': self.train_losses[-1] if self.train_losses else 0,
            'val_loss': epoch_loss,
            'val_accuracy': metrics['accuracy'],
            'val_f1': metrics['f1'],
            'val_balanced_acc': metrics['balanced_accuracy']
        }
        self.training_history.append(history_entry)

        # 检查是否需要保存最佳模型
        current_lr = self.optimizer.param_groups[0]['lr']
        accuracy_improvement = metrics['accuracy'] - self.best_val_accuracy
        balanced_acc_improvement = metrics['balanced_accuracy'] - self.best_val_balanced_acc

        # 更严格的最佳模型判断标准
        save_model = False
        improvement_type = ""

        if metrics['accuracy'] >= 0.97:
            # 达到97%精度，总是保存
            save_model = True
            improvement_type = "REACHED_97%"
        elif accuracy_improvement > 0.0015 and metrics['balanced_accuracy'] > 0.96:
            # 显著精度提升
            save_model = True
            improvement_type = f"ACC_IMPROVE_{accuracy_improvement:.4%}"
        elif balanced_acc_improvement > 0.002:
            # 平衡精度显著提升
            save_model = True
            improvement_type = f"BALANCED_IMPROVE_{balanced_acc_improvement:.4%}"
        elif metrics['accuracy'] > self.best_val_accuracy:
            # 轻微精度提升
            improvement_type = f"MINOR_IMPROVE_{accuracy_improvement:.4%}"

        if save_model:
            self.best_val_accuracy = max(self.best_val_accuracy, metrics['accuracy'])
            self.best_val_f1 = max(self.best_val_f1, metrics['f1'])
            self.best_val_balanced_acc = max(self.best_val_balanced_acc, metrics['balanced_accuracy'])
            self.best_epoch = epoch
            self.early_stop_counter = 0

            self.save_checkpoint(epoch, is_best=True, metrics=metrics)
            self.logger.info(f'🎯 保存最佳模型 [{improvement_type}]')
            self.logger.info(f'  当前最佳: Acc={self.best_val_accuracy:.4%}, '
                           f'F1={self.best_val_f1:.4%}, '
                           f'Balanced={self.best_val_balanced_acc:.4%}')
        else:
            self.early_stop_counter += 1
            self.logger.info(f'⚠️  早停计数器: {self.early_stop_counter}/{self.patience}')

        # 检查早停
        if self.early_stop_counter >= self.patience:
            self.logger.warning(f'🛑 早停触发！连续{self.patience}个epoch无显著提升')
            return epoch_loss, metrics, True

        # 检查是否达到目标
        if self.best_val_accuracy >= 0.97:
            self.logger.info(f'🎉 🎉 🎉 达到目标精度97%! 当前精度: {self.best_val_accuracy:.4%}')
            return epoch_loss, metrics, True

        return epoch_loss, metrics, False

    def save_checkpoint(self, epoch, is_best=False, metrics=None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_accuracy,
            'best_val_f1': self.best_val_f1,
            'best_val_balanced_acc': self.best_val_balanced_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'val_f1_scores': self.val_f1_scores,
            'training_history': self.training_history,
            'config': self.config,
            'validation_metrics': metrics
        }

        # 创建检查点目录
        checkpoint_dir = 'checkpoints/high_accuracy_training'
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 保存最新检查点
        latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)

        # 保存最佳模型
        if is_best and metrics is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            acc_str = f"{metrics['accuracy']:.4f}"[2:]  # 去掉0.
            best_path = os.path.join(checkpoint_dir,
                                   f'best_model_acc_{acc_str}_epoch{epoch+1}_{timestamp}.pth')
            torch.save(checkpoint, best_path)

            # 保存指标到文本文件
            metrics_file = os.path.join(checkpoint_dir, f'best_metrics_epoch{epoch+1}.txt')
            with open(metrics_file, 'w') as f:
                f.write(f"Epoch: {epoch + 1}\n")
                f.write(f"Validation Accuracy: {metrics['accuracy']:.4%}\n")
                f.write(f"F1 Score: {metrics['f1']:.4%}\n")
                f.write(f"Precision: {metrics['precision']:.4%}\n")
                f.write(f"Recall: {metrics['recall']:.4%}\n")
                f.write(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4%}\n")
                f.write(f"Specificity: {metrics['specificity']:.4%}\n")
                f.write(f"TP: {metrics['tp']}, TN: {metrics['tn']}, FP: {metrics['fp']}, FN: {metrics['fn']}\n")

            self.logger.info(f'🏆 最佳模型已保存: {best_path}')
            self.logger.info(f'📊 详细指标: {metrics_file}')

        self.logger.info(f'💾 检查点已保存: {latest_path} (Epoch {epoch+1})')


def get_model_config_from_checkpoint(checkpoint_path):
    """从检查点推断模型配置"""
    try:
        import numpy.core.multiarray
        torch.serialization.add_safe_globals([numpy.core.multiarray.scalar])

        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # 默认配置
        default_config = {
            'num_classes': 2,
            'pretrained': True,
            'appearance_dim': 256,
            'motion_dim': 256,
            'transformer_dim': 256,  # 增加维度
            'num_heads': 8,  # 增加注意力头
            'num_layers': 3,  # 增加层数
        }

        # 如果检查点中有config，尝试使用
        if 'config' in checkpoint:
            checkpoint_config = checkpoint['config']

            # 过滤掉不支持的参数
            valid_params = ['num_classes', 'pretrained', 'appearance_dim', 'motion_dim',
                          'transformer_dim', 'num_heads', 'num_layers']

            for key in valid_params:
                if key in checkpoint_config:
                    default_config[key] = checkpoint_config[key]

            # 如果之前精度很高，增加模型容量
            if 'best_val_acc' in checkpoint and checkpoint['best_val_acc'] > 0.96:
                print("检测到高精度模型，保持原配置")
            else:
                default_config['transformer_dim'] = 256
                default_config['num_heads'] = 8

        return default_config

    except Exception as e:
        print(f"读取检查点配置失败: {e}")
        # 使用已知能工作的配置
        return {
            'num_classes': 2,
            'pretrained': True,
            'appearance_dim': 256,
            'motion_dim': 256,
            'transformer_dim': 128,
            'num_heads': 4,
            'num_layers': 2
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='高精度继续训练 - 目标：验证集精度≥97%')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/multimodal_best.pth',
                       help='检查点文件路径')
    parser.add_argument('--batch_size', type=int, default=4, help='批处理大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=5e-6, help='微调学习率')
    parser.add_argument('--max_frames', type=int, default=16, help='最大帧数')
    parser.add_argument('--frame_size', type=int, default=224, help='帧尺寸')
    parser.add_argument('--use_amp', action='store_true', default=True, help='启用混合精度训练')
    parser.add_argument('--patience', type=int, default=25, help='早停耐心值')
    parser.add_argument('--target_acc', type=float, default=0.97, help='目标精度')
    parser.add_argument('--conservative', action='store_true', default=True,
                       help='使用保守配置（如果检查点精度已很高）')
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("🎯 高精度继续训练 - 目标：验证集精度≥97%")
    logger.info(f"目标精度: {args.target_acc:.2%}")
    logger.info(f"使用检查点: {args.checkpoint}")
    logger.info(f"命令行参数: {vars(args)}")

    # 检查检查点是否存在
    if not os.path.exists(args.checkpoint):
        logger.error(f"检查点文件不存在: {args.checkpoint}")
        return

    # 初始化内存管理器
    memory_manager = MemoryManager(max_memory_percent=85)
    memory_manager.start_monitoring()

    try:
        # 创建数据集
        logger.info("📊 创建数据集...")
        data_dir = r'E:\python project\deepfake-video-detection\data\processed\splits'

        train_dataset = CachedMultimodalDataset(
            data_dir=data_dir,
            split='train',
            max_frames=args.max_frames,
            frame_size=args.frame_size,
            use_flow=True
        )

        val_dataset = CachedMultimodalDataset(
            data_dir=data_dir,
            split='val',
            max_frames=args.max_frames,
            frame_size=args.frame_size,
            use_flow=True
        )

        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=multimodal_collate_fn,
            num_workers=0,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=multimodal_collate_fn,
            num_workers=0,
            pin_memory=True
        )

        # 获取模型配置
        logger.info("🔄 创建模型...")
        if args.conservative:
            # 使用保守配置
            model_config = {
                'num_classes': 2,
                'pretrained': True,
                'appearance_dim': 256,
                'motion_dim': 256,
                'transformer_dim': 128,
                'num_heads': 4,
                'num_layers': 2
            }
            logger.info("使用保守配置（transformer_dim=128, num_heads=4, num_layers=2）")
        else:
            model_config = get_model_config_from_checkpoint(args.checkpoint)

        logger.info(f"模型配置: {model_config}")

        # 创建模型
        model = SafeMultimodalTransformer(**model_config)

        # 训练配置
        train_config = {
            'learning_rate': args.lr,
            'weight_decay': 0.01,
            'epochs': args.epochs,
            'patience': args.patience,
            'use_amp': args.use_amp,
            'target_accuracy': args.target_acc
        }

        # 创建训练器并加载检查点
        trainer = HighAccuracyTrainer(
            model, train_loader, val_loader, train_config, args.checkpoint
        )

        logger.info(f"开始高精度训练...")
        logger.info(f"总epochs: {train_config['epochs']}, 起始epoch: {trainer.start_epoch + 1}")
        logger.info(f"目标精度: ≥{args.target_acc:.2%}, 当前最佳: {trainer.best_val_accuracy:.4%}")

        # 训练循环
        for epoch in range(trainer.start_epoch, train_config['epochs']):
            logger.info(f"\n{'='*80}")
            logger.info(f"开始第 {epoch + 1}/{train_config['epochs']} 轮训练")
            logger.info(f"{'='*80}")

            # 强制内存清理
            memory_manager.force_cleanup()

            # 训练
            train_loss, train_metrics = trainer.train_epoch(epoch)

            # 验证
            memory_manager.force_cleanup()
            val_loss, val_metrics, stop_training = trainer.validate(epoch)

            # 记录结果
            logger.info(f"\n第 {epoch + 1} 轮完成:")
            logger.info(f"Train - Acc: {train_metrics['accuracy']:.4%}, "
                       f"Balanced: {train_metrics['balanced_accuracy']:.4%}")
            logger.info(f"Val   - Acc: {val_metrics['accuracy']:.4%}, "
                       f"Balanced: {val_metrics['balanced_accuracy']:.4%}")
            logger.info(f"最佳精度: {trainer.best_val_accuracy:.4%} (epoch {trainer.best_epoch + 1})")

            # 每3个epoch保存一次检查点
            if (epoch + 1) % 3 == 0:
                trainer.save_checkpoint(epoch, is_best=False)

            memory_manager.force_cleanup()

            # 检查是否停止训练
            if stop_training:
                if trainer.best_val_accuracy >= args.target_acc:
                    logger.info(f"🎉 成功达到目标精度{args.target_acc:.2%}!")
                else:
                    logger.warning("训练因早停而终止")
                break

        # 训练总结
        logger.info(f"\n{'='*80}")
        logger.info("🎉 高精度训练完成！")
        logger.info(f"最终最佳验证准确率: {trainer.best_val_accuracy:.4%}")
        logger.info(f"最佳平衡准确率: {trainer.best_val_balanced_acc:.4%}")
        logger.info(f"最佳F1分数: {trainer.best_val_f1:.4%}")
        logger.info(f"最佳模型在 epoch {trainer.best_epoch + 1}")

        # 分析精度提升
        if trainer.val_accuracies:
            initial_accuracy = trainer.val_accuracies[0]
            final_improvement = trainer.best_val_accuracy - initial_accuracy
            logger.info(f"精度提升: {final_improvement:.4%}")

            if trainer.best_val_accuracy >= args.target_acc:
                logger.info("✅ 成功达到目标精度！")
            elif trainer.best_val_accuracy >= 0.97:
                logger.info("✅ 达到97%精度！")
            else:
                logger.info("⚠️  未达到目标精度，建议调整训练策略")

        # 绘制详细的训练曲线
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            plt.figure(figsize=(16, 10))

            epochs_range = range(1, len(trainer.train_losses) + 1)

            # 损失曲线
            plt.subplot(2, 3, 1)
            if trainer.train_losses:
                plt.plot(epochs_range, trainer.train_losses, label='Train Loss', marker='o', markersize=3)
            if trainer.val_losses:
                plt.plot(epochs_range, trainer.val_losses, label='Val Loss', marker='s', markersize=3)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.title('Training and Validation Loss')

            # 精度曲线
            plt.subplot(2, 3, 2)
            if trainer.val_accuracies:
                plt.plot(epochs_range, trainer.val_accuracies, label='Val Accuracy',
                        color='blue', marker='^', markersize=4, linewidth=2)
            plt.axhline(y=args.target_acc, color='r', linestyle='--',
                       linewidth=2, label=f'Target ({args.target_acc:.2%})')
            if trainer.best_val_accuracy > 0:
                plt.axhline(y=trainer.best_val_accuracy, color='g', linestyle=':',
                           linewidth=2, label=f'Best: {trainer.best_val_accuracy:.2%}')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.title('Validation Accuracy Progress')

            # F1分数曲线
            plt.subplot(2, 3, 3)
            if trainer.val_f1_scores:
                plt.plot(epochs_range, trainer.val_f1_scores, label='Val F1 Score',
                        color='orange', marker='d', markersize=4)
            plt.xlabel('Epoch')
            plt.ylabel('F1 Score')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.title('F1 Score Progress')

            # 平衡精度曲线
            plt.subplot(2, 3, 4)
            if trainer.training_history:
                balanced_acc = [h['val_balanced_acc'] for h in trainer.training_history]
                plt.plot(epochs_range, balanced_acc, label='Balanced Accuracy',
                        color='purple', marker='*', markersize=4)
            plt.xlabel('Epoch')
            plt.ylabel('Balanced Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.title('Balanced Accuracy Progress')

            plt.tight_layout()

            # 保存图表
            plot_dir = 'checkpoints/high_accuracy_training/plots'
            os.makedirs(plot_dir, exist_ok=True)

            plot_path = os.path.join(plot_dir, f'training_progress_acc_{trainer.best_val_accuracy:.4f}.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            logger.info(f"📈 详细训练进度图已保存至: {plot_path}")

        except Exception as e:
            logger.warning(f"绘制训练曲线失败: {e}")

        # 保存最终训练报告
        report_path = 'checkpoints/high_accuracy_training/final_report.txt'
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("高精度训练最终报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总训练轮数: {len(trainer.train_losses)}\n")
            f.write(f"最佳验证精度: {trainer.best_val_accuracy:.4%}\n")
            f.write(f"最佳平衡精度: {trainer.best_val_balanced_acc:.4%}\n")
            f.write(f"最佳F1分数: {trainer.best_val_f1:.4%}\n")
            f.write(f"最佳模型所在轮次: {trainer.best_epoch + 1}\n")
            f.write(f"是否达到目标精度({args.target_acc:.2%}): {'是' if trainer.best_val_accuracy >= args.target_acc else '否'}\n\n")

            f.write("训练历史:\n")
            for history in trainer.training_history[-10:]:  # 最后10轮
                f.write(f"Epoch {history['epoch']+1}: "
                       f"Train Loss={history['train_loss']:.4f}, "
                       f"Val Loss={history['val_loss']:.4f}, "
                       f"Val Acc={history['val_accuracy']:.4%}\n")

        logger.info(f"📋 最终报告已保存至: {report_path}")

    except Exception as e:
        logger.error(f"训练失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        memory_manager.emergency_cleanup()
    finally:
        memory_manager.stop_monitoring()


if __name__ == "__main__":
    main()