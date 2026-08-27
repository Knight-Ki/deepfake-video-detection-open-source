import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import logging
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class ModelTrainer:
    """模型训练器"""

    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logging.getLogger(__name__)

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.logger.info(f"使用设备: {self.device}")

        # 损失函数
        if 'class_weights' in config:
            weights = torch.tensor(config['class_weights']).float().to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4)
        )

        # 学习率调度器 - 修复参数问题
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=3,
            factor=0.5
        )

        # 训练状态
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, (videos, labels, paths) in enumerate(pbar):
            videos = videos.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(videos)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{running_loss / (batch_idx + 1):.4f}'
            })

        # 计算训练指标
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        self.train_losses.append(epoch_loss)

        self.logger.info(f'Train Epoch {epoch + 1}: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, F1: {epoch_f1:.4f}')

        return epoch_loss, epoch_acc, epoch_f1

    def validate(self, epoch):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')
            for videos, labels, paths in pbar:
                videos = videos.to(self.device)
                labels = labels.to(self.device)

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
        epoch_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        # 计算每个类别的精确率、召回率和F1分数
        epoch_precision_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
        epoch_recall_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
        epoch_f1_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(epoch_acc)

        # 学习率调度
        self.scheduler.step(epoch_loss)

        # 打印详细指标
        self.logger.info(f'Val Epoch {epoch + 1}:')
        self.logger.info(f'  Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')
        self.logger.info(f'  Precision: {epoch_precision:.4f}, Recall: {epoch_recall:.4f}, F1: {epoch_f1:.4f}')
        self.logger.info(f'  各类别指标:')
        self.logger.info(
            f'    真实视频 - Precision: {epoch_precision_class[0]:.4f}, Recall: {epoch_recall_class[0]:.4f}, F1: {epoch_f1_class[0]:.4f}')
        self.logger.info(
            f'    伪造视频 - Precision: {epoch_precision_class[1]:.4f}, Recall: {epoch_recall_class[1]:.4f}, F1: {epoch_f1_class[1]:.4f}')

        # 保存最佳模型
        if epoch_acc > self.best_val_acc:
            self.best_val_acc = epoch_acc
            self.best_val_loss = epoch_loss
            self.save_checkpoint(epoch, is_best=True)
            self.logger.info(f'🎯 新的最佳模型! 验证准确率: {self.best_val_acc:.4f}')

        return epoch_loss, epoch_acc, epoch_f1

    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }

        # 确保保存目录存在
        os.makedirs('checkpoints', exist_ok=True)

        # 保存最新检查点
        torch.save(checkpoint, f'checkpoints/latest_checkpoint.pth')

        if is_best:
            torch.save(checkpoint, f'checkpoints/best_model.pth')

    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_acc = checkpoint['best_val_acc']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.val_accuracies = checkpoint['val_accuracies']

        self.logger.info(f'加载检查点，epoch: {checkpoint["epoch"]}, 最佳准确率: {self.best_val_acc:.4f}')

        return checkpoint['epoch']