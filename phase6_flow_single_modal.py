#!/usr/bin/env python3
"""
单模态光流模型训练脚本 - 带进度条、详细准确率、断点恢复和日志召回率
"""

import os
import sys
import torch
import argparse
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from models.baseline_models import FlowOnlyModel
    from data_loader.multimodal_dataset import CachedMultimodalDataset, multimodal_collate_fn
    from training.trainer import ModelTrainer
    from training.loss import get_loss_function
    from torch.utils.data import DataLoader

    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


def setup_logging():
    """设置日志"""
    import logging
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'phase6_flow_training.log'), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class FlowDatasetAdapter:
    """适配器：将多模态数据集转换为仅光流数据集"""

    def __init__(self, multimodal_dataset):
        self.dataset = multimodal_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # 从多模态数据集中获取数据，但只返回光流部分
        rgb_frames, flow_frames, label, video_path = self.dataset[idx]
        return flow_frames, label, video_path


def flow_collate_fn(batch):
    """光流数据的collate函数"""
    flow_batch, labels, paths = [], [], []

    for flow, label, path in batch:
        flow_batch.append(flow)
        labels.append(label)
        paths.append(path)

    # 堆叠: [B, T, 2, H, W]
    flow_tensor = torch.stack(flow_batch)
    label_tensor = torch.tensor(labels)

    return flow_tensor, label_tensor, list(paths)


class EnhancedFlowTrainer(ModelTrainer):
    """增强版光流训练器，添加进度条、详细指标计算和断点恢复"""

    def __init__(self, model, train_loader, val_loader, config, resume_path=None):
        super().__init__(model, train_loader, val_loader, config)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        # 初始化最佳指标和训练进度
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.best_val_recall = 0.0  # 新增：最佳验证召回率
        self.start_epoch = 0  # 起始epoch（断点恢复用）

        # 加载断点（如果指定）
        if resume_path:
            self._load_checkpoint(resume_path)

    def _load_checkpoint(self, checkpoint_path):
        """加载断点状态（修复PyTorch 2.6兼容性问题）"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"断点文件不存在: {checkpoint_path}")

        print(f"🔄 正在加载断点: {checkpoint_path}")

        # 在方法内部重新导入，确保在异常处理中可用
        import torch
        import numpy as np

        try:
            # 方法1: 首先尝试使用 weights_only=True (PyTorch 2.6+ 推荐方式)
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            print("✅ 使用 weights_only=True 加载成功")
        except Exception as e1:
            print(f"⚠️  方法1失败: {e1}")
            try:
                # 方法2: 如果方法1失败，尝试使用 weights_only=False
                print("🔄 尝试使用 weights_only=False...")
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                print("✅ 使用 weights_only=False 加载成功")
            except Exception as e2:
                print(f"⚠️  方法2失败: {e2}")
                try:
                    # 方法3: 如果都失败，尝试使用允许的全局变量
                    print("🔄 尝试使用安全全局变量...")
                    import torch.serialization
                    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
                        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
                    print("✅ 使用安全全局变量加载成功")
                except Exception as e3:
                    print(f"⚠️  方法3失败: {e3}")
                    # 方法4: 最后尝试不使用 weights_only 参数（兼容旧版本）
                    print("🔄 尝试兼容模式加载...")
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    print("✅ 兼容模式加载成功")

        # 恢复核心训练状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1  # 从下一个epoch继续
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.best_val_recall = checkpoint.get('best_val_recall', 0.0)  # 恢复最佳召回率

        print(f"✅ 从断点恢复成功: {checkpoint_path}")
        print(f"  恢复 epoch: {self.start_epoch}/{self.config['epochs']}")
        print(f"  最佳验证准确率: {self.best_val_acc:.4f} | 最佳验证召回率: {self.best_val_recall:.4f}")

    def _save_checkpoint(self, epoch):
        """保存断点（修复保存格式）"""
        checkpoint_dir = "checkpoints/breakpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 断点文件名（包含epoch标识）
        checkpoint_name = f"flow_breakpoint_epoch_{epoch}.pth"
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

        # 保存关键状态（使用更兼容的格式）
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_f1': self.best_val_f1,
            'best_val_recall': self.best_val_recall,
            'config': self.config
        }

        # 使用更兼容的保存方式
        torch.save(checkpoint_data, checkpoint_path, _use_new_zipfile_serialization=False)

        return checkpoint_path

    def train_epoch(self, epoch):
        """带进度条的训练轮次，返回召回率"""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        # 使用tqdm创建进度条
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.config['epochs']} [训练]",
            unit="batch"
        )

        for batch in pbar:
            # 解包光流数据并移动到设备
            flow_frames, labels, _ = batch
            flow_frames = flow_frames.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(flow_frames)  # 光流模型输入
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 累计损失
            batch_loss = loss.item()
            total_loss += batch_loss * flow_frames.size(0)

            # 记录预测结果
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 更新进度条显示
            pbar.set_postfix({
                "batch_loss": f"{batch_loss:.4f}",
                "avg_loss": f"{total_loss / len(all_preds):.4f}"
            })

        # 计算 epoch 级指标
        epoch_loss = total_loss / len(self.train_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        # 打印训练轮次总结
        print(f"\n训练轮次 {epoch + 1} 指标:")
        print(f"损失: {epoch_loss:.4f} | 准确率: {epoch_acc:.4f} | "
              f"精确率: {epoch_precision:.4f} | 召回率: {epoch_recall:.4f} | F1: {epoch_f1:.4f}")

        # 返回4个值（新增召回率）
        return epoch_loss, epoch_acc, epoch_f1, epoch_recall

    def validate(self, epoch):
        """带进度条的验证过程，返回召回率"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            # 使用tqdm创建进度条
            pbar = tqdm(
                self.val_loader,
                desc=f"Epoch {epoch + 1}/{self.config['epochs']} [验证]",
                unit="batch"
            )

            for batch in pbar:
                flow_frames, labels, _ = batch
                flow_frames = flow_frames.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(flow_frames)  # 光流模型输入
                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * flow_frames.size(0)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                # 更新进度条显示
                pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

        # 计算验证指标
        val_loss = total_loss / len(self.val_loader.dataset)
        val_acc = accuracy_score(all_labels, all_preds)
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        # 计算每个类别的准确率
        class_correct = [0] * 2
        class_total = [0] * 2
        for label, pred in zip(all_labels, all_preds):
            class_correct[label] += (label == pred)
            class_total[label] += 1
        class_acc = [class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(2)]

        # 打印验证总结
        print(f"验证轮次 {epoch + 1} 指标:")
        print(f"损失: {val_loss:.4f} | 准确率: {val_acc:.4f} | "
              f"精确率: {val_precision:.4f} | 召回率: {val_recall:.4f} | F1: {val_f1:.4f}")
        print(f"类别准确率 - 真实视频: {class_acc[0]:.4f}, 伪造视频: {class_acc[1]:.4f}\n")

        # 更新最佳指标（新增召回率）
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
        if val_f1 > self.best_val_f1:
            self.best_val_f1 = val_f1
        if val_recall > self.best_val_recall:
            self.best_val_recall = val_recall

        # 返回4个值（新增召回率）
        return val_loss, val_acc, val_f1, val_recall


def main():
    parser = argparse.ArgumentParser(description='阶段6：单模态光流模型训练（支持断点恢复和日志召回率）')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits')
    parser.add_argument('--backbone', type=str, default='resnet18', choices=['resnet18', 'resnet50'])
    parser.add_argument('--loss', type=str, default='cross_entropy',
                        choices=['cross_entropy', 'focal', 'weighted_cross_entropy'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_frames', type=int, default=16)
    parser.add_argument('--resume', type=str, default=None,
                        help='断点文件路径（格式：checkpoints/breakpoints/flow_breakpoint_epoch_X.pth）')
    args = parser.parse_args()

    # 设置日志
    logger = setup_logging()
    logger.info("开始阶段6：单模态光流模型训练...")
    logger.info(f"使用骨干网络: {args.backbone}")
    logger.info(f"使用损失函数: {args.loss}")
    if args.resume:
        logger.info(f"从断点续训: {args.resume}")

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    if torch.cuda.is_available():
        logger.info(f'GPU: {torch.cuda.get_device_name()}')

    try:
        # 创建数据加载器 - 使用多模态数据集但只取光流部分
        logger.info("创建数据加载器...")

        train_multimodal = CachedMultimodalDataset(
            data_dir=args.splits_dir,
            split='train',
            max_frames=args.max_frames,
            frame_size=224,
            use_flow=True
        )
        train_dataset = FlowDatasetAdapter(train_multimodal)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=flow_collate_fn,
            num_workers=0
        )

        val_multimodal = CachedMultimodalDataset(
            data_dir=args.splits_dir,
            split='val',
            max_frames=args.max_frames,
            frame_size=224,
            use_flow=True
        )
        val_dataset = FlowDatasetAdapter(val_multimodal)

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=flow_collate_fn,
            num_workers=0
        )

        logger.info(f"数据集加载完成 - 训练集: {len(train_dataset)} 样本, 验证集: {len(val_dataset)} 样本")

        # 创建模型
        logger.info(f"创建光流模型，骨干网络: {args.backbone}")
        model = FlowOnlyModel(
            num_classes=2,
            pretrained=True,
            backbone=args.backbone
        )

        # 统计参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")

        # 训练配置
        train_config = {
            'learning_rate': args.lr,
            'weight_decay': 1e-4,
            'class_weights': [1.0, 1.0],
            'epochs': args.epochs
        }

        # 初始化损失函数
        criterion = get_loss_function(args.loss)

        # 创建增强版训练器
        trainer = EnhancedFlowTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=train_config,
            resume_path=args.resume
        )
        # 手动设置损失函数（兼容原有逻辑）
        trainer.criterion = criterion

        # 开始训练
        logger.info(f"开始训练，共 {args.epochs} 个epochs（从epoch {trainer.start_epoch + 1} 开始）...")

        for epoch in range(trainer.start_epoch, args.epochs):
            # 训练（接收召回率返回值）
            train_loss, train_acc, train_f1, train_recall = trainer.train_epoch(epoch)

            # 验证（接收召回率返回值）
            val_loss, val_acc, val_f1, val_recall = trainer.validate(epoch)

            # 保存断点
            checkpoint_path = trainer._save_checkpoint(epoch)
            logger.info(f"已保存断点至: {checkpoint_path}")

            # 日志记录（新增训练/验证召回率）
            logger.info(f"Epoch {epoch + 1}/{args.epochs} 完成: "
                        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train Recall: {train_recall:.4f}, Train F1: {train_f1:.4f} | "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val Recall: {val_recall:.4f}, Val F1: {val_f1:.4f}")

        logger.info("训练完成！")
        logger.info(f"最佳验证准确率: {trainer.best_val_acc:.4f}")
        logger.info(f"最佳验证召回率: {trainer.best_val_recall:.4f}")
        logger.info(f"最佳验证F1分数: {trainer.best_val_f1:.4f}")

        # 保存最终模型
        experiment_name = f"flow_only_{args.backbone}_{args.loss}_{datetime.now().strftime('%m%d_%H%M')}"
        os.makedirs("checkpoints", exist_ok=True)
        final_model_path = f"checkpoints/{experiment_name}_final.pth"
        torch.save(model.state_dict(), final_model_path)
        logger.info(f"最终模型保存至: {final_model_path}")

    except Exception as e:
        logger.error(f"训练过程中出现错误: {str(e)}", exc_info=True)
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise e


if __name__ == "__main__":
    main()