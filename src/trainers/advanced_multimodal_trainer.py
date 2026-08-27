# advanced_multimodal_trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm
import logging
from datetime import datetime
import os


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class AdvancedMultimodalTrainer:
    """高级多模态训练器 - 专为性能超越设计"""

    def __init__(self, model, train_loader, val_loader, config, logger=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 高级损失函数
        self.criterion_main = FocalLoss(alpha=0.25, gamma=2.0)
        self.criterion_aux = nn.CrossEntropyLoss()

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5),
            betas=(0.9, 0.999)
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.get('learning_rate', 1e-4),
            steps_per_epoch=len(train_loader),
            epochs=config.get('epochs', 20),
            pct_start=0.3,
            anneal_strategy='cos'
        )

        # 混合精度训练
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.device.type == 'cuda')

        # 训练状态
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': []
        }

        self.logger.info("初始化高级多模态训练器")
        self.logger.info(f"设备: {self.device}, 混合精度: {self.scaler.is_enabled()}")

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, (rgb_batch, flow_batch, labels, _) in enumerate(pbar):
            rgb_batch = rgb_batch.to(self.device)
            flow_batch = flow_batch.to(self.device)
            labels = labels.to(self.device)

            # 混合精度训练
            with torch.cuda.amp.autocast(enabled=self.device.type == 'cuda'):
                # 前向传播
                if hasattr(self.model, 'aux_classifier1'):
                    outputs, aux1, aux2, _ = self.model(rgb_batch, flow_batch)

                    # 多任务损失
                    main_loss = self.criterion_main(outputs, labels)
                    aux_loss1 = self.criterion_aux(aux1, labels) * 0.3
                    aux_loss2 = self.criterion_aux(aux2, labels) * 0.2
                    loss = main_loss + aux_loss1 + aux_loss2
                else:
                    outputs = self.model(rgb_batch, flow_batch)
                    loss = self.criterion_main(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # 统计
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss / (batch_idx + 1):.4f}',
                'LR': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })

        # 计算指标
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        self.history['train_loss'].append(epoch_loss)
        self.history['train_acc'].append(epoch_acc)
        self.history['train_f1'].append(epoch_f1)

        return epoch_loss, epoch_acc, epoch_f1

    def validate(self, epoch):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')
            for rgb_batch, flow_batch, labels, _ in pbar:
                rgb_batch = rgb_batch.to(self.device)
                flow_batch = flow_batch.to(self.device)
                labels = labels.to(self.device)

                # 前向传播
                with torch.cuda.amp.autocast(enabled=self.device.type == 'cuda'):
                    outputs = self.model(rgb_batch, flow_batch)
                    loss = self.criterion_main(outputs, labels)

                total_loss += loss.item()

                # 获取预测和概率
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        # 计算指标
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
        epoch_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

        # 计算AUC
        try:
            positive_probs = [p[1] for p in all_probs]
            epoch_auc = roc_auc_score(all_labels, positive_probs)
        except:
            epoch_auc = 0.0

        self.history['val_loss'].append(epoch_loss)
        self.history['val_acc'].append(epoch_acc)
        self.history['val_f1'].append(epoch_f1)

        # 保存最佳模型
        if epoch_acc > self.best_val_acc:
            self.best_val_acc = epoch_acc
            self.best_val_f1 = epoch_f1
            self.save_checkpoint(epoch, is_best=True)
            self.logger.info(f"🎯 新的最佳模型! 准确率: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f}")

        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'f1': epoch_f1,
            'precision': epoch_precision,
            'recall': epoch_recall,
            'auc': epoch_auc
        }

    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_f1': self.best_val_f1,
            'history': self.history,
            'config': self.config
        }

        # 创建检查点目录
        checkpoint_dir = 'checkpoints/enhanced'
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 保存常规检查点
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch + 1}.pth')
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if is_best:
            best_path = os.path.join(checkpoint_dir, 'enhanced_multimodal_best.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"💾 最佳模型已保存: {best_path}")

    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.history = checkpoint.get('history', self.history)

        start_epoch = checkpoint['epoch'] + 1
        self.logger.info(f"📥 加载检查点: {checkpoint_path}")
        self.logger.info(f"从epoch {start_epoch}继续训练, 最佳准确率: {self.best_val_acc:.4f}")

        return start_epoch

    def train(self, epochs, resume_from=None):
        """完整的训练流程"""
        start_epoch = 0

        # 恢复训练
        if resume_from and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)

        self.logger.info(f"开始训练，共{epochs}个epoch，从epoch {start_epoch + 1}开始")

        for epoch in range(start_epoch, epochs):
            self.logger.info(f"\n{'=' * 60}")
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.logger.info(f"{'=' * 60}")

            # 训练
            train_loss, train_acc, train_f1 = self.train_epoch(epoch)

            # 验证
            val_metrics = self.validate(epoch)

            # 打印结果
            self.logger.info(f"训练结果: 损失={train_loss:.4f}, 准确率={train_acc:.4f}, F1={train_f1:.4f}")
            self.logger.info(f"验证结果: 准确率={val_metrics['accuracy']:.4f}, F1={val_metrics['f1']:.4f}")
            self.logger.info(f"          Precision={val_metrics['precision']:.4f}, Recall={val_metrics['recall']:.4f}")
            self.logger.info(f"          AUC={val_metrics['auc']:.4f}")

            # 定期保存
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, is_best=False)

        self.logger.info(f"\n🎉 训练完成！最佳验证准确率: {self.best_val_acc:.4f}")
        self.logger.info(f"最佳验证F1分数: {self.best_val_f1:.4f}")

        return self.history