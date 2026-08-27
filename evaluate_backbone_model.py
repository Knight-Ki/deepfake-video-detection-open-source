# evaluate_phase5_final_fixed.py

import os
import sys
import argparse  # 添加这行！
import torch
import torch.nn as nn
import numpy as np
import json
import logging
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from data_loader.video_dataset import VideoDataset
from models.baseline_models import RGBOnlyModel


def setup_logging(model_name):
    """设置日志"""
    log_dir = "logs/evaluation_final"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"eval_{model_name}_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def simple_collate_fn(batch):
    """简单但有效的collate_fn"""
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
                last_frame = video[-1:]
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


def load_model(checkpoint_path, device='cuda'):
    """加载训练好的模型"""
    logger = logging.getLogger(__name__)

    if not os.path.exists(checkpoint_path):
        logger.error(f"模型文件不存在: {checkpoint_path}")
        raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")

    logger.info(f"正在加载模型: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 获取模型配置
    backbone = checkpoint.get('backbone', 'efficientnet')
    use_noise = checkpoint.get('use_noise', False)
    noise_prob = checkpoint.get('noise_prob', 0)

    logger.info(f"模型配置:")
    logger.info(f"  骨干网络: {backbone}")
    logger.info(f"  噪声增强: {'是' if use_noise else '否'}")
    if use_noise:
        logger.info(f"  噪声概率: {noise_prob}")

    # 创建模型实例
    model = RGBOnlyModel(
        num_classes=2,
        pretrained=False,
        backbone=backbone
    )

    # 加载模型权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"✅ 模型加载成功")
    logger.info(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")

    # 显示训练时的最佳指标
    if 'best_val_acc' in checkpoint:
        logger.info(f"训练时最佳验证准确率: {checkpoint['best_val_acc']:.4f}")
    if 'best_val_recall' in checkpoint:
        logger.info(f"训练时最佳验证召回率: {checkpoint['best_val_recall']:.4f}")

    return model, checkpoint


def evaluate_model_comprehensive(model, data_loader, device='cuda'):
    """全面评估模型性能"""
    logger = logging.getLogger(__name__)

    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    all_paths = []

    logger.info("开始全面评估模型...")

    with torch.no_grad():
        for videos, labels, paths in tqdm(data_loader, desc="评估进度"):
            if videos.shape[0] == 0:
                continue

            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 前向传播
            outputs = model(videos)

            # 获取预测结果
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)

            # 收集结果
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_paths.extend(paths)

    # 转换为numpy数组
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probabilities = np.array(all_probabilities)

    # 基本统计
    logger.info(f"评估完成，总样本数: {len(all_labels)}")
    logger.info(f"类别分布 - 真实: {(all_labels == 0).sum()}, 虚假: {(all_labels == 1).sum()}")
    logger.info(f"预测分布 - 真实: {(all_predictions == 0).sum()}, 虚假: {(all_predictions == 1).sum()}")

    return {
        'predictions': all_predictions,
        'labels': all_labels,
        'probabilities': all_probabilities,
        'paths': all_paths
    }


def calculate_detailed_metrics(results, class_names=None):
    """计算详细的评估指标"""
    if class_names is None:
        class_names = ['真实', '虚假']

    predictions = results['predictions']
    labels = results['labels']
    probabilities = results['probabilities']

    # 基础指标
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='weighted', zero_division=0)
    recall = recall_score(labels, predictions, average='weighted', zero_division=0)
    f1 = f1_score(labels, predictions, average='weighted', zero_division=0)

    # 每类指标
    precision_per_class = precision_score(labels, predictions, average=None, zero_division=0)
    recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(labels, predictions)

    # 分类报告
    report = classification_report(labels, predictions, target_names=class_names, zero_division=0, output_dict=True)

    # ROC-AUC（对于二分类）
    if len(np.unique(labels)) == 2:
        try:
            # 使用类别1的概率作为正类概率
            roc_auc = roc_auc_score(labels, probabilities[:, 1])
            fpr, tpr, thresholds = roc_curve(labels, probabilities[:, 1])
            roc_info = {
                'roc_auc': float(roc_auc),
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': thresholds.tolist()
            }
        except Exception as e:
            print(f"计算ROC-AUC时出错: {e}")
            roc_info = None
    else:
        roc_info = None

    metrics = {
        'overall': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
        },
        'per_class': {
            'precision': [float(p) for p in precision_per_class],
            'recall': [float(r) for r in recall_per_class],
            'f1_score': [float(f) for f in f1_per_class]
        },
        'confusion_matrix': cm.tolist(),
        'class_names': class_names,
        'classification_report': report,
        'roc_info': roc_info,
        'sample_count': len(labels)
    }

    return metrics


def save_visualizations(results, metrics, save_dir, model_name):
    """保存可视化结果"""
    os.makedirs(save_dir, exist_ok=True)

    # 1. 混淆矩阵
    cm = np.array(metrics['confusion_matrix'])
    class_names = metrics['class_names']

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': '样本数量'})
    plt.title('混淆矩阵', fontsize=16, fontweight='bold')
    plt.ylabel('真实标签', fontsize=12)
    plt.xlabel('预测标签', fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(save_dir, f'{model_name}_confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 2. ROC曲线（如果是二分类）
    if metrics['roc_info'] is not None:
        plt.figure(figsize=(10, 8))
        roc_info = metrics['roc_info']
        plt.plot(roc_info['fpr'], roc_info['tpr'],
                 color='darkorange', lw=2,
                 label=f'ROC曲线 (AUC = {roc_info["roc_auc"]:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假正例率', fontsize=12)
        plt.ylabel('真正例率', fontsize=12)
        plt.title('ROC曲线', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        roc_path = os.path.join(save_dir, f'{model_name}_roc_curve.png')
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()

    # 3. 类别概率分布
    plt.figure(figsize=(12, 8))

    # 真实样本的概率分布
    real_indices = np.where(results['labels'] == 0)[0]
    fake_indices = np.where(results['labels'] == 1)[0]

    if len(real_indices) > 0:
        real_probs = results['probabilities'][real_indices, 1]  # 被预测为虚假的概率
        plt.hist(real_probs, bins=30, alpha=0.5, label='真实视频', color='blue', edgecolor='black')

    if len(fake_indices) > 0:
        fake_probs = results['probabilities'][fake_indices, 1]  # 被预测为虚假的概率
        plt.hist(fake_probs, bins=30, alpha=0.5, label='虚假视频', color='red', edgecolor='black')

    plt.xlabel('预测为虚假的概率', fontsize=12)
    plt.ylabel('样本数量', fontsize=12)
    plt.title('类别概率分布', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    prob_path = os.path.join(save_dir, f'{model_name}_probability_distribution.png')
    plt.savefig(prob_path, dpi=300, bbox_inches='tight')
    plt.close()

    return cm_path


def analyze_errors(results, class_names):
    """分析错误分类的样本"""
    predictions = results['predictions']
    labels = results['labels']
    probabilities = results['probabilities']
    paths = results['paths']

    # 找出错误分类的样本
    error_indices = np.where(predictions != labels)[0]

    error_analysis = {
        'total_samples': len(predictions),
        'correct_predictions': len(predictions) - len(error_indices),
        'incorrect_predictions': len(error_indices),
        'error_rate': len(error_indices) / len(predictions),
        'error_types': {
            'false_positive': 0,  # 真实被预测为虚假
            'false_negative': 0  # 虚假被预测为真实
        },
        'error_samples': []
    }

    # 分析错误类型
    for idx in error_indices:
        true_label = int(labels[idx])
        pred_label = int(predictions[idx])

        if true_label == 0 and pred_label == 1:  # 假正例
            error_analysis['error_types']['false_positive'] += 1
        elif true_label == 1 and pred_label == 0:  # 假负例
            error_analysis['error_types']['false_negative'] += 1

        # 收集前50个错误样本的详细信息
        if len(error_analysis['error_samples']) < 50:
            confidence = float(max(probabilities[idx]))

            error_analysis['error_samples'].append({
                'index': int(idx),
                'file_path': paths[idx],
                'true_label': true_label,
                'predicted_label': pred_label,
                'confidence': confidence,
                'probabilities': probabilities[idx].tolist(),
                'error_type': 'FP' if true_label == 0 else 'FN'
            })

    return error_analysis


def save_evaluation_results(results, metrics, error_analysis, save_dir, model_name, checkpoint_info, split):
    """保存完整的评估结果"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. 保存详细预测结果（CSV格式）
    predictions_file = os.path.join(save_dir, f'{model_name}_predictions_{timestamp}.csv')
    with open(predictions_file, 'w', encoding='utf-8') as f:
        f.write("file_path,true_label,predicted_label,probability_real,probability_fake,confidence,is_correct\n")
        for i, path in enumerate(results['paths']):
            true_label = results['labels'][i]
            pred_label = results['predictions'][i]
            prob_real = results['probabilities'][i][0]
            prob_fake = results['probabilities'][i][1]
            confidence = max(prob_real, prob_fake)
            is_correct = 1 if true_label == pred_label else 0

            f.write(f"{path},{true_label},{pred_label},{prob_real:.6f},{prob_fake:.6f},{confidence:.6f},{is_correct}\n")

    # 2. 保存评估指标（JSON格式）
    metrics_file = os.path.join(save_dir, f'{model_name}_metrics_{timestamp}.json')

    complete_metrics = {
        'model_info': {
            'model_name': model_name,
            'backbone': checkpoint_info.get('backbone', 'unknown'),
            'use_noise': checkpoint_info.get('use_noise', False),
            'noise_prob': checkpoint_info.get('noise_prob', 0),
            'training_best_acc': checkpoint_info.get('best_val_acc', 0),
            'training_best_recall': checkpoint_info.get('best_val_recall', 0),
            'checkpoint_path': os.path.abspath(args.model_path)
        },
        'evaluation_metrics': metrics,
        'error_analysis': error_analysis,
        'evaluation_time': timestamp,
        'evaluation_dataset': split
    }

    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(complete_metrics, f, indent=2, ensure_ascii=False)

    # 3. 保存文本报告
    report_file = os.path.join(save_dir, f'{model_name}_report_{timestamp}.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"模型评估报告\n")
        f.write(f"{'=' * 60}\n\n")

        f.write(f"模型信息:\n")
        f.write(f"  模型名称: {model_name}\n")
        f.write(f"  骨干网络: {checkpoint_info.get('backbone', 'unknown')}\n")
        f.write(f"  噪声增强: {'是' if checkpoint_info.get('use_noise', False) else '否'}\n")
        if checkpoint_info.get('use_noise', False):
            f.write(f"  噪声概率: {checkpoint_info.get('noise_prob', 0)}\n")
        f.write(f"  训练最佳准确率: {checkpoint_info.get('best_val_acc', 0):.4f}\n")
        f.write(f"  训练最佳召回率: {checkpoint_info.get('best_val_recall', 0):.4f}\n")
        f.write(f"  评估数据集: {split}\n")
        f.write(f"  评估时间: {timestamp}\n\n")

        f.write(f"{'=' * 60}\n")
        f.write(f"评估结果:\n")
        f.write(f"{'=' * 60}\n\n")

        f.write(f"整体指标:\n")
        f.write(f"  准确率: {metrics['overall']['accuracy']:.4f}\n")
        f.write(f"  精确率: {metrics['overall']['precision']:.4f}\n")
        f.write(f"  召回率: {metrics['overall']['recall']:.4f}\n")
        f.write(f"  F1分数: {metrics['overall']['f1_score']:.4f}\n")
        if metrics.get('roc_info') and 'roc_auc' in metrics['roc_info']:
            f.write(f"  ROC-AUC: {metrics['roc_info']['roc_auc']:.4f}\n")
        f.write(f"  样本总数: {metrics['sample_count']}\n\n")

        f.write(f"每类指标:\n")
        for i, class_name in enumerate(metrics['class_names']):
            f.write(f"  {class_name}:\n")
            f.write(f"    精确率: {metrics['per_class']['precision'][i]:.4f}\n")
            f.write(f"    召回率: {metrics['per_class']['recall'][i]:.4f}\n")
            f.write(f"    F1分数: {metrics['per_class']['f1_score'][i]:.4f}\n")

        f.write(f"\n错误分析:\n")
        f.write(f"  总样本数: {error_analysis['total_samples']}\n")
        f.write(f"  正确预测: {error_analysis['correct_predictions']}\n")
        f.write(f"  错误预测: {error_analysis['incorrect_predictions']}\n")
        f.write(f"  错误率: {error_analysis['error_rate']:.4f}\n")
        f.write(f"  假正例(FP): {error_analysis['error_types']['false_positive']}\n")
        f.write(f"  假负例(FN): {error_analysis['error_types']['false_negative']}\n")

        if error_analysis['error_samples']:
            f.write(f"\n前10个错误分类样本:\n")
            for i, sample in enumerate(error_analysis['error_samples'][:10]):
                f.write(f"  {i + 1}. {sample['file_path']}\n")
                f.write(f"      真实: {metrics['class_names'][sample['true_label']]}, ")
                f.write(f"预测: {metrics['class_names'][sample['predicted_label']]}, ")
                f.write(f"置信度: {sample['confidence']:.4f}, ")
                f.write(f"类型: {sample['error_type']}\n")

        f.write(f"\n{'=' * 60}\n")
        f.write(f"详细分类报告:\n")
        f.write(f"{'=' * 60}\n\n")

        # 格式化分类报告
        report_dict = metrics['classification_report']
        for class_name in metrics['class_names'] + ['macro avg', 'weighted avg']:
            if class_name in report_dict:
                f.write(f"{class_name}:\n")
                f.write(f"  精确率: {report_dict[class_name]['precision']:.4f}\n")
                f.write(f"  召回率: {report_dict[class_name]['recall']:.4f}\n")
                f.write(f"  F1分数: {report_dict[class_name]['f1-score']:.4f}\n")
                f.write(f"  支持数: {report_dict[class_name]['support']}\n")
                f.write("\n")

    return predictions_file, metrics_file, report_file


def main():
    parser = argparse.ArgumentParser(description='全面评估阶段5训练模型')
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型检查点路径 (.pth 文件)')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits',
                        help='数据分割目录')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'val'],
                        help='评估哪个数据集分割')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--max_frames', type=int, default=8,
                        help='最大帧数')
    parser.add_argument('--frame_size', type=int, default=224,
                        help='帧大小')
    parser.add_argument('--output_dir', type=str, default='phase5_evaluation_results',
                        help='输出目录')
    parser.add_argument('--class_names', type=str, default='真实,虚假',
                        help='类别名称，用逗号分隔')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='运行设备')

    global args
    args = parser.parse_args()

    # 设置设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA不可用，将使用CPU")
        args.device = 'cpu'

    device = torch.device(args.device)

    # 设置日志
    model_name = os.path.splitext(os.path.basename(args.model_path))[0]
    logger = setup_logging(model_name)

    logger.info("🚀 开始全面评估阶段5训练模型")
    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"数据集: {args.split}")
    logger.info(f"设备: {device}")
    logger.info(f"批次大小: {args.batch_size}")

    try:
        # 1. 加载模型
        model, checkpoint_info = load_model(args.model_path, device)

        # 2. 创建数据集
        dataset = VideoDataset(
            data_dir=args.splits_dir,
            split=args.split,
            max_frames=args.max_frames,
            frame_size=args.frame_size
        )

        logger.info(f"数据集: {args.split}, 样本数: {len(dataset)}")

        # 3. 创建数据加载器
        data_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=simple_collate_fn,
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )

        # 4. 评估模型
        results = evaluate_model_comprehensive(model, data_loader, device)

        # 5. 计算指标
        class_names = args.class_names.split(',')
        metrics = calculate_detailed_metrics(results, class_names)

        # 6. 分析错误
        error_analysis = analyze_errors(results, class_names)

        # 7. 保存可视化结果
        save_dir = os.path.join(args.output_dir, model_name)
        os.makedirs(save_dir, exist_ok=True)

        visualization_paths = save_visualizations(results, metrics, save_dir, model_name)

        # 8. 保存完整结果
        predictions_file, metrics_file, report_file = save_evaluation_results(
            results, metrics, error_analysis, save_dir, model_name, checkpoint_info, args.split
        )

        # 9. 打印总结
        logger.info("\n" + "=" * 60)
        logger.info("评估总结:")
        logger.info("=" * 60)

        logger.info(f"📊 整体指标:")
        logger.info(f"  准确率: {metrics['overall']['accuracy']:.4f}")
        logger.info(f"  精确率: {metrics['overall']['precision']:.4f}")
        logger.info(f"  召回率: {metrics['overall']['recall']:.4f}")
        logger.info(f"  F1分数: {metrics['overall']['f1_score']:.4f}")

        if metrics.get('roc_info') and 'roc_auc' in metrics['roc_info']:
            logger.info(f"  ROC-AUC: {metrics['roc_info']['roc_auc']:.4f}")

        logger.info(f"\n🔍 错误分析:")
        logger.info(f"  总样本数: {error_analysis['total_samples']}")
        logger.info(f"  正确预测: {error_analysis['correct_predictions']}")
        logger.info(f"  错误预测: {error_analysis['incorrect_predictions']}")
        logger.info(f"  错误率: {error_analysis['error_rate']:.4f}")
        logger.info(f"  假正例(FP): {error_analysis['error_types']['false_positive']}")
        logger.info(f"  假负例(FN): {error_analysis['error_types']['false_negative']}")

        # 与训练时对比（如果是验证集）
        if args.split == 'val' and 'best_val_acc' in checkpoint_info:
            train_acc = checkpoint_info['best_val_acc']
            eval_acc = metrics['overall']['accuracy']
            diff = abs(eval_acc - train_acc)

            logger.info(f"\n📈 与训练时对比:")
            logger.info(f"  训练时最佳验证准确率: {train_acc:.4f}")
            logger.info(f"  当前评估准确率: {eval_acc:.4f}")
            logger.info(f"  差异: {diff:.4f}")

            if diff < 0.05:
                logger.info("  ✅ 评估结果与训练时接近，模型泛化良好！")
            elif diff < 0.1:
                logger.info("  ⚠️  评估结果与训练时有中等差异")
            else:
                logger.info("  ❗ 评估结果与训练时差异较大，可能存在过拟合")

        logger.info(f"\n💾 结果已保存:")
        logger.info(f"  预测结果: {predictions_file}")
        logger.info(f"  评估指标: {metrics_file}")
        logger.info(f"  文本报告: {report_file}")
        logger.info(f"  可视化图表: {save_dir}/")

        logger.info(f"\n🎉 评估完成！")

    except Exception as e:
        logger.error(f"评估过程中出现错误: {e}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()