#!/usr/bin/env python3
"""
实验：数据增强策略对比实验
评估噪声增强、MixUp、CutMix对单模态RGB模型性能的影响
承接算法2的动态配置参数：噪声概率0.5，MixUp/CutMix α=0.2
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# 导入模块
from data_loader.video_dataset import VideoDataset, collate_fn
from models.baseline_models import SimpleCNNBaseline, AppearanceBaseline
from run_phase3_single_modal_RGB import (
    NoisyVideoDataset, SimpleNoiseAugmentation,
    SingleModalNoisyTrainer, setup_logging
)


class DataAugmentationExperiment:
    """数据增强策略对比实验"""

    def __init__(self, args):
        self.args = args
        self.results = defaultdict(list)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 实验配置（继承算法2参数）
        self.augmentation_configs = {
            'baseline': {
                'name': 'Baseline',
                'noise_augment': False,
                'mixup': False,
                'cutmix': False,
                'desc': '无数据增强，作为基线'
            },
            'noise_only': {
                'name': 'Noise Only',
                'noise_augment': True,
                'mixup': False,
                'cutmix': False,
                'desc': f'仅噪声增强（概率={args.noise_prob}）'
            },
            'mixup_only': {
                'name': 'MixUp Only',
                'noise_augment': False,
                'mixup': True,
                'cutmix': False,
                'desc': f'仅MixUp增强（α={args.mixup_alpha}）'
            },
            'cutmix_only': {
                'name': 'CutMix Only',
                'noise_augment': False,
                'mixup': False,
                'cutmix': True,
                'desc': f'仅CutMix增强（α={args.cutmix_alpha}）'
            },
            'noise_mixup': {
                'name': 'Noise + MixUp',
                'noise_augment': True,
                'mixup': True,
                'cutmix': False,
                'desc': f'噪声增强 + MixUp组合'
            },
            'noise_cutmix': {
                'name': 'Noise + CutMix',
                'noise_augment': True,
                'mixup': False,
                'cutmix': True,
                'desc': f'噪声增强 + CutMix组合'
            },
            'all_augments': {
                'name': 'All Augments',
                'noise_augment': True,
                'mixup': True,
                'cutmix': False,  # MixUp和CutMix不同时使用
                'desc': f'所有增强策略（噪声+MixUp）'
            }
        }

        # 根据命令行参数筛选要测试的配置
        if args.experiment_type == 'all':
            self.configs_to_test = self.augmentation_configs
        elif args.experiment_type == 'noise_variants':
            self.configs_to_test = {k: v for k, v in self.augmentation_configs.items()
                                    if 'noise' in k or k == 'baseline'}
        elif args.experiment_type == 'mixup_variants':
            self.configs_to_test = {k: v for k, v in self.augmentation_configs.items()
                                    if 'mixup' in k or 'cutmix' in k or k == 'baseline'}
        else:
            self.configs_to_test = {args.experiment_type: self.augmentation_configs[args.experiment_type]}

    def create_train_dataset(self, config):
        """根据配置创建训练数据集"""
        if config['noise_augment']:
            return NoisyVideoDataset(
                data_dir=self.args.splits_dir,
                split='train',
                max_frames=self.args.max_frames,
                frame_size=self.args.frame_size,
                noise_augment=True,
                noise_prob=self.args.noise_prob,
                debug=False
            )
        else:
            return VideoDataset(
                data_dir=self.args.splits_dir,
                split='train',
                max_frames=self.args.max_frames,
                frame_size=self.args.frame_size
            )

    def run_single_experiment(self, config_key, config):
        """运行单个实验"""
        print(f"\n{'=' * 60}")
        print(f"开始实验: {config['name']}")
        print(f"描述: {config['desc']}")
        print(f"{'=' * 60}")

        # 设置日志
        log_name = f"exp_{config_key}_{datetime.now().strftime('%m%d_%H%M')}"
        logger = setup_logging(log_name)

        # 创建数据集
        train_dataset = self.create_train_dataset(config)
        val_dataset = VideoDataset(
            data_dir=self.args.splits_dir,
            split='val',
            max_frames=self.args.max_frames,
            frame_size=self.args.frame_size
        )

        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        # 创建模型
        if self.args.model == 'simple_cnn':
            model = SimpleCNNBaseline(num_classes=2, pretrained=True)
            model_name = f"exp_{config_key}_simple_cnn"
        else:
            model = AppearanceBaseline(num_classes=2, pretrained=True)
            model_name = f"exp_{config_key}_appearance_lstm"

        # 训练配置
        train_config = {
            'learning_rate': self.args.lr,
            'weight_decay': 1e-4,
            'class_weights': [1.0, 1.0],
            'epochs': self.args.epochs
        }

        # 创建训练器
        trainer = SingleModalNoisyTrainer(
            model,
            train_loader,
            val_loader,
            train_config,
            model_name=model_name,
            use_mixup=config['mixup'],
            use_cutmix=config['cutmix']
        )
        trainer.criterion = nn.CrossEntropyLoss()

        # 记录训练过程
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        val_recalls = []
        val_f1s = []

        # 训练循环
        best_val_acc = 0.0
        best_epoch = 0

        for epoch in range(self.args.epochs):
            # 训练
            train_loss, train_acc, train_f1 = trainer.train_epoch(epoch)
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 验证
            val_loss, val_acc, val_f1 = trainer.validate(epoch)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            val_f1s.append(val_f1)

            # 计算验证召回率（需要手动计算）
            # 这里复用validate方法中的召回率计算
            val_recall = self._compute_recall(trainer, val_loader)
            val_recalls.append(val_recall)

            logger.info(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                        f"Val Loss={val_loss:.4f}, Acc={val_acc:.4f}, Recall={val_recall:.4f}, F1={val_f1:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1

        # 最终测试（在测试集上）
        test_acc, test_recall, test_f1 = self.evaluate_on_testset(trainer)

        # 收集结果
        experiment_result = {
            'config_key': config_key,
            'config_name': config['name'],
            'best_val_acc': best_val_acc,
            'best_val_epoch': best_epoch,
            'final_val_acc': val_accs[-1] if val_accs else 0,
            'final_val_recall': val_recalls[-1] if val_recalls else 0,
            'final_val_f1': val_f1s[-1] if val_f1s else 0,
            'test_acc': test_acc,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs,
            'val_recalls': val_recalls,
            'val_f1s': val_f1s,
            'model_name': model_name,
            'params': {
                'noise_prob': self.args.noise_prob,
                'mixup_alpha': self.args.mixup_alpha,
                'cutmix_alpha': self.args.cutmix_alpha,
                'epochs': self.args.epochs,
                'batch_size': self.args.batch_size,
                'lr': self.args.lr
            }
        }

        self.results[config_key] = experiment_result

        # 保存单独的实验结果
        self._save_single_result(experiment_result)

        return experiment_result

    def _compute_recall(self, trainer, loader):
        """计算召回率"""
        trainer.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for videos, labels, _ in loader:
                videos = videos.to(trainer.device)
                labels = labels.to(trainer.device)
                outputs = trainer.model(videos)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        return recall_score(all_labels, all_preds, average='weighted', zero_division=0)

    def evaluate_on_testset(self, trainer):
        """在测试集上评估"""
        test_dataset = VideoDataset(
            data_dir=self.args.splits_dir,
            split='test',
            max_frames=self.args.max_frames,
            frame_size=self.args.frame_size
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        trainer.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for videos, labels, _ in test_loader:
                videos = videos.to(trainer.device)
                labels = labels.to(trainer.device)
                outputs = trainer.model(videos)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        # 计算混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)

        return acc, recall, f1

    def _save_single_result(self, result):
        """保存单个实验结果"""
        exp_dir = f"experiments/data_augmentation/{result['config_key']}"
        os.makedirs(exp_dir, exist_ok=True)

        # 保存结果
        result_to_save = {k: v for k, v in result.items()
                          if not isinstance(v, list)}  # 排除列表
        with open(os.path.join(exp_dir, 'results.json'), 'w') as f:
            json.dump(result_to_save, f, indent=2)

        # 保存训练曲线
        self._plot_training_curves(result, exp_dir)

    def _plot_training_curves(self, result, save_dir):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 损失曲线
        axes[0, 0].plot(result['train_losses'], label='Train Loss', marker='o')
        axes[0, 0].plot(result['val_losses'], label='Val Loss', marker='s')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title(f'{result["config_name"]} - Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 准确率曲线
        axes[0, 1].plot(result['train_accs'], label='Train Acc', marker='o')
        axes[0, 1].plot(result['val_accs'], label='Val Acc', marker='s')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # 召回率曲线
        if 'val_recalls' in result and result['val_recalls']:
            axes[1, 0].plot(result['val_recalls'], label='Val Recall', marker='o', color='green')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Recall')
            axes[1, 0].set_title('Recall Curve')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # F1曲线
        if 'val_f1s' in result and result['val_f1s']:
            axes[1, 1].plot(result['val_f1s'], label='Val F1', marker='s', color='orange')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1 Score')
            axes[1, 1].set_title('F1 Score Curve')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
        plt.close()

    def run_all_experiments(self):
        """运行所有实验"""
        print(f"\n{'=' * 70}")
        print("开始数据增强策略对比实验")
        print(f"实验数量: {len(self.configs_to_test)}")
        print(f"实验配置: {list(self.configs_to_test.keys())}")
        print(f"设备: {self.device}")
        print(f"{'=' * 70}\n")

        for config_key, config in self.configs_to_test.items():
            try:
                self.run_single_experiment(config_key, config)
            except Exception as e:
                print(f"❌ 实验 {config['name']} 失败: {e}")
                import traceback
                traceback.print_exc()
                continue

        # 汇总所有结果
        self.summarize_results()

    def summarize_results(self):
        """汇总实验结果"""
        print(f"\n{'=' * 70}")
        print("实验结果汇总")
        print(f"{'=' * 70}")

        summary_data = []
        for config_key, result in self.results.items():
            summary_data.append({
                '配置': result['config_name'],
                '最佳验证准确率': f"{result['best_val_acc']:.4f} (Epoch {result['best_val_epoch']})",
                '最终验证准确率': f"{result['final_val_acc']:.4f}",
                '最终验证召回率': f"{result['final_val_recall']:.4f}",
                '最终验证F1': f"{result['final_val_f1']:.4f}",
                '测试准确率': f"{result['test_acc']:.4f}",
                '测试召回率': f"{result['test_recall']:.4f}",
                '测试F1': f"{result['test_f1']:.4f}"
            })

        # 打印表格
        df = pd.DataFrame(summary_data)
        print(df.to_string(index=False))

        # 保存汇总结果
        save_dir = "experiments/data_augmentation/summary"
        os.makedirs(save_dir, exist_ok=True)

        df.to_csv(os.path.join(save_dir, 'experiment_summary.csv'), index=False, encoding='utf-8')

        # 绘制对比图
        self._plot_comparison()

        # 找出最佳配置
        best_config = max(self.results.values(), key=lambda x: x['test_acc'])
        print(f"\n{'=' * 70}")
        print(f"🏆 最佳配置: {best_config['config_name']}")
        print(f"   测试准确率: {best_config['test_acc']:.4f}")
        print(f"   测试召回率: {best_config['test_recall']:.4f}")
        print(f"   测试F1分数: {best_config['test_f1']:.4f}")
        print(f"{'=' * 70}")

        # 保存最佳配置信息
        with open(os.path.join(save_dir, 'best_config.json'), 'w') as f:
            json.dump({
                'best_config': best_config['config_name'],
                'best_config_key': best_config['config_key'],
                'test_acc': best_config['test_acc'],
                'test_recall': best_config['test_recall'],
                'test_f1': best_config['test_f1'],
                'params': best_config['params']
            }, f, indent=2)

    def _plot_comparison(self):
        """绘制各配置对比图"""
        if not self.results:
            return

        config_names = [r['config_name'] for r in self.results.values()]
        test_accs = [r['test_acc'] for r in self.results.values()]
        test_recalls = [r['test_recall'] for r in self.results.values()]
        test_f1s = [r['test_f1'] for r in self.results.values()]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 准确率对比
        bars1 = axes[0].bar(range(len(config_names)), test_accs, color='steelblue', alpha=0.7)
        axes[0].set_xlabel('数据增强策略')
        axes[0].set_ylabel('测试准确率')
        axes[0].set_title('不同数据增强策略的测试准确率对比')
        axes[0].set_xticks(range(len(config_names)))
        axes[0].set_xticklabels(config_names, rotation=45, ha='right')
        axes[0].set_ylim([0, 1])

        # 添加数值标签
        for bar, val in zip(bars1, test_accs):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # 召回率对比
        bars2 = axes[1].bar(range(len(config_names)), test_recalls, color='coral', alpha=0.7)
        axes[1].set_xlabel('数据增强策略')
        axes[1].set_ylabel('测试召回率')
        axes[1].set_title('不同数据增强策略的测试召回率对比')
        axes[1].set_xticks(range(len(config_names)))
        axes[1].set_xticklabels(config_names, rotation=45, ha='right')
        axes[1].set_ylim([0, 1])

        for bar, val in zip(bars2, test_recalls):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # F1分数对比
        bars3 = axes[2].bar(range(len(config_names)), test_f1s, color='seagreen', alpha=0.7)
        axes[2].set_xlabel('数据增强策略')
        axes[2].set_ylabel('测试F1分数')
        axes[2].set_title('不同数据增强策略的测试F1分数对比')
        axes[2].set_xticks(range(len(config_names)))
        axes[2].set_xticklabels(config_names, rotation=45, ha='right')
        axes[2].set_ylim([0, 1])

        for bar, val in zip(bars3, test_f1s):
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig('experiments/data_augmentation/summary/comparison.png', dpi=150)
        plt.close()

        print(f"✅ 对比图已保存至: experiments/data_augmentation/summary/comparison.png")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='数据增强策略对比实验')

    # 实验配置
    parser.add_argument('--experiment_type', type=str, default='all',
                        choices=['all', 'noise_variants', 'mixup_variants',
                                 'baseline', 'noise_only', 'mixup_only',
                                 'cutmix_only', 'noise_mixup', 'noise_cutmix', 'all_augments'],
                        help='实验类型')

    # 模型配置
    parser.add_argument('--model', type=str, default='simple_cnn',
                        choices=['simple_cnn', 'appearance_lstm'],
                        help='模型类型')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=20, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--max_frames', type=int, default=8, help='最大帧数')
    parser.add_argument('--frame_size', type=int, default=224, help='帧尺寸')

    # 增强参数（算法2配置）
    parser.add_argument('--noise_prob', type=float, default=0.5,
                        help='噪声增强概率（算法2第5-13行）')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                        help='MixUp的Beta分布α参数（算法2第9行）')
    parser.add_argument('--cutmix_alpha', type=float, default=0.2,
                        help='CutMix的Beta分布α参数（算法2第10行）')

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    print("=" * 70)
    print("数据增强策略对比实验")
    print("=" * 70)
    print(f"实验配置参数（算法2）:")
    print(f"  - 噪声增强概率: {args.noise_prob}")
    print(f"  - MixUp α参数: {args.mixup_alpha}")
    print(f"  - CutMix α参数: {args.cutmix_alpha}")
    print(f"  - 训练轮数: {args.epochs}")
    print(f"  - 批次大小: {args.batch_size}")
    print("=" * 70)

    # 创建实验对象
    experiment = DataAugmentationExperiment(args)

    # 运行实验
    experiment.run_all_experiments()

    print("\n✅ 所有实验完成！")


if __name__ == "__main__":
    main()