# run_phase7_all_models_evaluation_final.py
# !/usr/bin/env python3
"""
阶段7：完整模型测试集评估脚本（最终版）
移除有问题的模型，修复Excel中文乱码问题
"""

import os
import sys
import torch
import argparse
import json
import pandas as pd
import logging
from datetime import datetime
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from tqdm import tqdm
import codecs

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.multimodal_dataset import CachedMultimodalDataset, multimodal_collate_fn
    from models.baseline_models import RGBOnlyModel, FlowOnlyModel, SimpleCNNBaseline
    from models.multimodal_transformer import SafeMultimodalTransformer
    from torch.utils.data import DataLoader

    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


def setup_logging():
    """设置日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'phase7_final_evaluation_{timestamp}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, log_filename), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class TestDataset(CachedMultimodalDataset):
    """测试数据集类"""

    def __init__(self, test_dir, max_frames=8, frame_size=224):
        super().__init__(
            data_dir=test_dir,
            split='test',
            max_frames=max_frames,
            frame_size=frame_size,
            use_flow=True
        )
        self.logger = logging.getLogger(__name__)


class ModelLoader:
    """模型加载器，修复加载问题"""

    def __init__(self, logger):
        self.logger = logger

    def load_model_info(self):
        """定义要加载的模型信息 - 移除有问题的Focal Loss模型"""
        model_infos = [
            # 1. SimpleCNN最佳模型
            {
                'path': 'E:/python project/deepfake-video-detection/checkpoints/single_modal_RGB_noisy/best_simple_cnn_RGB_noisy_best.pth',
                'name': 'SimpleCNN_Best',
                'type': 'rgb_only',
                'model_class': 'SimpleCNNBaseline',
                'backbone': None,
                'description': 'SimpleCNN最佳模型（噪声增强）'
            },
            # 2. 多模态Transformer模型（原始最佳模型）
            {
                'path': 'E:/python project/deepfake-video-detection/checkpoints/multimodal_best.pth',
                'name': 'Multimodal_Transformer_Best',
                'type': 'multimodal',
                'model_class': 'SafeMultimodalTransformer',
                'backbone': None,
                'description': '多模态Transformer最佳模型（原始）'
            },
            # 3. 光流模型
            {
                'path': 'E:/python project/deepfake-video-detection/checkpoints/flow_only_resnet18_focal_1114_0519_final.pth',
                'name': 'Flow_Only_Focal',
                'type': 'flow_only',
                'model_class': 'FlowOnlyModel',
                'backbone': 'resnet18',
                'description': '光流模型（Focal Loss）'
            },
            # 4. EfficientNet最佳模型（从phase5替换原来的EfficientNet模型）
            {
                'path': 'E:/python project/deepfake-video-detection/checkpoints/phase5_complete_fixed/backbone_efficientnet_complete_best.pth',
                'name': 'EfficientNet_Complete_Best',
                'type': 'rgb_only',
                'model_class': 'RGBOnlyModel',
                'backbone': 'efficientnet',
                'description': 'EfficientNet完整最佳模型（来自phase5）'
            },
            # 5. 高精度模型（重要：这是多模态Transformer模型）
            {
                'path': 'E:/python project/deepfake-video-detection/checkpoints/high_accuracy_training/best_model_acc_9663_epoch8_20260118_172641.pth',
                'name': 'High_Accuracy_Model',
                'type': 'multimodal',
                'model_class': 'SafeMultimodalTransformer',
                'backbone': None,
                'description': '高精度多模态Transformer模型（96.63%准确率）'
            }
            # 注意：已移除有问题的 Multimodal_Focal_Loss_New 模型
        ]

        # 检查文件是否存在
        valid_models = []
        for model_info in model_infos:
            if os.path.exists(model_info['path']):
                valid_models.append(model_info)
                self.logger.info(f"✅ 找到模型: {model_info['name']}")
            else:
                self.logger.warning(f"⚠️ 模型文件不存在: {model_info['path']}")

        if not valid_models:
            raise ValueError("❌ 没有找到任何有效的模型文件")

        self.logger.info(f"📋 总共找到 {len(valid_models)} 个有效模型")
        return valid_models

    def load_model(self, model_info):
        """加载单个模型"""
        try:
            model_path = model_info['path']
            model_name = model_info['name']
            model_type = model_info['type']
            model_class = model_info['model_class']
            backbone = model_info['backbone']

            self.logger.info(f"\n📥 正在加载: {model_name} ({model_class})")

            # 特殊处理：EfficientNet完整最佳模型
            if model_name == 'EfficientNet_Complete_Best':
                return self._load_efficientnet_complete_model(model_info)

            # 根据模型类创建模型实例
            if model_class == 'SafeMultimodalTransformer':
                model = SafeMultimodalTransformer(
                    num_classes=2,
                    pretrained=False,
                    appearance_dim=256,
                    motion_dim=256,
                    transformer_dim=128,
                    num_heads=4,
                    num_layers=2
                )
            elif model_class == 'FlowOnlyModel':
                model = FlowOnlyModel(
                    num_classes=2,
                    pretrained=False,
                    backbone=backbone or 'resnet18'
                )
            elif model_class == 'RGBOnlyModel':
                model = RGBOnlyModel(
                    num_classes=2,
                    pretrained=False,
                    backbone=backbone or 'resnet18'
                )
            elif model_class == 'SimpleCNNBaseline':
                model = SimpleCNNBaseline(num_classes=2, pretrained=False)
            else:
                raise ValueError(f"未知的模型类: {model_class}")

            # 安全加载检查点
            checkpoint = self._safe_load_checkpoint(model_path)

            # 从检查点中提取状态字典
            state_dict = self._extract_state_dict(checkpoint)

            if state_dict is None:
                self.logger.error(f"❌ 无法从检查点提取状态字典: {model_name}")
                return None

            # 尝试加载权重
            try:
                # 先尝试严格加载
                model.load_state_dict(state_dict, strict=True)
                self.logger.info(f"✅ 严格加载成功: {model_name}")
            except Exception as e:
                self.logger.warning(f"⚠️  严格加载失败: {str(e)[:200]}")
                self.logger.info("🔄 尝试宽松加载...")

                # 宽松加载：只加载匹配的参数
                model_dict = model.state_dict()
                loaded_dict = {}

                for key, value in state_dict.items():
                    # 如果键完全匹配且形状相同
                    if key in model_dict and model_dict[key].shape == value.shape:
                        loaded_dict[key] = value
                    else:
                        # 尝试查找相似的键
                        for model_key in model_dict.keys():
                            if key.endswith(model_key) or model_key.endswith(key):
                                if model_dict[model_key].shape == value.shape:
                                    loaded_dict[model_key] = value
                                    self.logger.debug(f"  匹配: {key} -> {model_key}")
                                    break

                if loaded_dict:
                    model_dict.update(loaded_dict)
                    model.load_state_dict(model_dict, strict=False)
                    loaded_count = len(loaded_dict)
                    total_count = len(model_dict)
                    self.logger.info(f"✅ 宽松加载成功: {loaded_count}/{total_count} 参数已加载")
                else:
                    self.logger.error(f"❌ 无法加载任何参数到模型 {model_name}")
                    return None

            model.eval()

            return {
                'model': model,
                'name': model_name,
                'type': model_type,
                'class': model_class,
                'path': model_path,
                'description': model_info['description'],
                'backbone': backbone
            }

        except Exception as e:
            self.logger.error(f"❌ 加载失败 {model_info['name']}: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None

    def _load_efficientnet_complete_model(self, model_info):
        """特殊加载EfficientNet完整最佳模型（从phase5）"""
        model_path = model_info['path']
        model_name = model_info['name']

        self.logger.info(f"🔧 特殊加载: {model_name} (来自phase5完整最佳模型)")

        # 创建模型实例
        model = RGBOnlyModel(
            num_classes=2,
            pretrained=False,
            backbone='efficientnet'
        )

        # 加载检查点
        checkpoint = self._safe_load_checkpoint(model_path)

        # 从检查点中提取模型权重
        state_dict = None
        if isinstance(checkpoint, dict):
            # 尝试不同的键名
            possible_keys = ['model_state_dict', 'state_dict', 'model', 'weights',
                             'backbone_efficientnet_complete_best']

            for key in possible_keys:
                if key in checkpoint:
                    state_dict = checkpoint[key]
                    if isinstance(state_dict, dict):
                        self.logger.info(f"📦 从键 '{key}' 提取状态字典")
                        break

            # 如果没有找到标准键，但检查点包含类似参数的键
            if state_dict is None:
                param_keys = [k for k in checkpoint.keys() if 'weight' in k or 'bias' in k or 'running_mean' in k]
                if param_keys:
                    self.logger.info(f"📦 从检查点中直接使用 {len(param_keys)} 个参数键")
                    state_dict = checkpoint
        else:
            # 如果不是字典，可能是直接的状态字典
            state_dict = checkpoint

        if state_dict is None:
            self.logger.error(f"❌ 无法从检查点提取状态字典: {model_name}")
            return None

        # 尝试加载权重
        try:
            # 先尝试严格加载
            model.load_state_dict(state_dict, strict=True)
            self.logger.info(f"✅ 严格加载成功: {model_name}")
        except Exception as e:
            self.logger.warning(f"⚠️  严格加载失败: {str(e)[:200]}")
            self.logger.info("🔄 尝试宽松加载...")

            # 宽松加载：只加载匹配的参数
            model_dict = model.state_dict()
            loaded_dict = {}

            for key, value in state_dict.items():
                # 如果键完全匹配且形状相同
                if key in model_dict and model_dict[key].shape == value.shape:
                    loaded_dict[key] = value
                else:
                    # 尝试查找相似的键
                    for model_key in model_dict.keys():
                        if key.endswith(model_key) or model_key.endswith(key):
                            if model_dict[model_key].shape == value.shape:
                                loaded_dict[model_key] = value
                                self.logger.debug(f"  匹配: {key} -> {model_key}")
                                break

            if loaded_dict:
                model_dict.update(loaded_dict)
                model.load_state_dict(model_dict, strict=False)
                loaded_count = len(loaded_dict)
                total_count = len(model_dict)
                self.logger.info(f"✅ 宽松加载成功: {loaded_count}/{total_count} 参数已加载")
            else:
                self.logger.error(f"❌ 无法加载任何参数到模型 {model_name}")
                return None

        model.eval()

        return {
            'model': model,
            'name': model_name,
            'type': model_info['type'],
            'class': model_info['model_class'],
            'path': model_path,
            'description': model_info['description'],
            'backbone': model_info['backbone']
        }

    def _safe_load_checkpoint(self, checkpoint_path):
        """安全加载检查点，处理PyTorch 2.6+兼容性"""
        self.logger.info(f"正在加载检查点: {checkpoint_path}")

        # 添加安全全局变量
        torch.serialization.add_safe_globals([np.core.multiarray.scalar])

        # 尝试不同的加载策略
        strategies = [
            {'weights_only': True, 'name': 'weights_only=True'},
            {'weights_only': False, 'name': 'weights_only=False'},
            {'weights_only': True, 'use_safe_globals': True, 'name': 'safe_globals+weights_only=True'}
        ]

        last_error = None

        for strategy in strategies:
            try:
                if strategy.get('use_safe_globals', False):
                    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
                        checkpoint = torch.load(
                            checkpoint_path,
                            map_location='cpu',
                            weights_only=strategy['weights_only']
                        )
                else:
                    checkpoint = torch.load(
                        checkpoint_path,
                        map_location='cpu',
                        weights_only=strategy['weights_only']
                    )

                self.logger.info(f"✅ 使用 {strategy['name']} 加载成功")
                return checkpoint

            except Exception as e:
                last_error = e
                self.logger.warning(f"⚠️  {strategy['name']} 失败: {str(e)[:100]}")
                continue

        # 如果所有策略都失败，尝试最后的兼容模式
        try:
            self.logger.info("🔄 尝试兼容模式加载...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            self.logger.info("✅ 兼容模式加载成功")
            return checkpoint
        except Exception as e:
            raise Exception(f"所有加载策略都失败。最后一个错误: {str(last_error)}")

    def _extract_state_dict(self, checkpoint):
        """从检查点提取状态字典"""
        if checkpoint is None:
            return None

        # 如果检查点已经是状态字典
        if isinstance(checkpoint, dict):
            # 查找常见的状态字典键
            possible_keys = ['model_state_dict', 'state_dict', 'model', 'weights']

            for key in possible_keys:
                if key in checkpoint:
                    state_dict = checkpoint[key]
                    if isinstance(state_dict, dict):
                        self.logger.info(f"📦 从键 '{key}' 提取状态字典")
                        return state_dict

            # 如果没有找到标准键，但检查点包含类似参数的键
            param_keys = [k for k in checkpoint.keys() if 'weight' in k or 'bias' in k or 'running_mean' in k]
            if param_keys:
                self.logger.info(f"📦 从检查点中直接使用 {len(param_keys)} 个参数键")
                return checkpoint

        # 如果不是字典，可能是直接的状态字典
        return checkpoint


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, device, logger):
        self.device = device
        self.logger = logger

    def evaluate(self, model_info, test_loader):
        """评估单个模型"""
        model = model_info['model']
        model_name = model_info['name']
        model_type = model_info['type']
        model_class = model_info['class']

        self.logger.info(f"\n🔍 开始评估: {model_name} ({model_class})")

        model.to(self.device)
        model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        all_scores = []  # 保存原始分数用于置信度分析

        total_batches = len(test_loader)

        with torch.no_grad():
            pbar = tqdm(test_loader, total=total_batches, desc=f"评估 {model_name}", unit="批次")

            for batch_idx, batch in enumerate(pbar):
                try:
                    rgb_data, flow_data, labels, _ = batch
                    rgb_data = rgb_data.to(self.device)
                    flow_data = flow_data.to(self.device)
                    labels = labels.to(self.device)

                    # 前向传播，根据模型类型处理
                    if model_type == 'multimodal':
                        outputs = model(rgb_data, flow_data)
                    elif model_type == 'flow_only':
                        outputs = model(flow_data)
                    else:  # rgb_only
                        outputs = model(rgb_data)

                    # 获取预测和概率
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)
                    scores = torch.max(probs, dim=1)[0]  # 最大概率作为置信度

                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs[:, 1].cpu().numpy())  # 伪造类概率
                    all_scores.extend(scores.cpu().numpy())

                    # 更新进度条
                    if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                        current_samples = (batch_idx + 1) * len(labels)
                        pbar.set_postfix({
                            "进度": f"{batch_idx + 1}/{total_batches}",
                            "样本": f"{current_samples}/{len(test_loader.dataset)}"
                        })

                except Exception as e:
                    self.logger.warning(f"批次 {batch_idx} 处理失败: {str(e)[:200]}")
                    continue

            pbar.close()

        if not all_preds:
            self.logger.error(f"❌ {model_name} 没有生成预测结果")
            return None

        # 计算评估指标
        return self._calculate_metrics(all_preds, all_labels, all_probs, all_scores, model_name)

    def _calculate_metrics(self, preds, labels, probs, scores, model_name):
        """计算评估指标"""
        # 基础指标
        accuracy = accuracy_score(labels, preds)
        precision = precision_score(labels, preds, average='weighted', zero_division=0)
        recall = recall_score(labels, preds, average='weighted', zero_division=0)
        f1 = f1_score(labels, preds, average='weighted')

        # 各类别指标
        precision_class = precision_score(labels, preds, average=None, zero_division=0)
        recall_class = recall_score(labels, preds, average=None, zero_division=0)

        # 混淆矩阵
        cm = confusion_matrix(labels, preds)

        # AUC-ROC
        auc_score = None
        try:
            if len(np.unique(labels)) == 2:
                auc_score = roc_auc_score(labels, probs)
        except Exception as e:
            self.logger.warning(f"AUC计算失败: {str(e)[:50]}")

        # 置信度统计
        avg_confidence = np.mean(scores) if scores else 0
        std_confidence = np.std(scores) if scores else 0

        # 各类别准确率
        class_correct = [0, 0]
        class_total = [0, 0]
        for label, pred in zip(labels, preds):
            class_correct[label] += (label == pred)
            class_total[label] += 1
        class_accuracy = [class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(2)]

        # 输出结果
        self.logger.info(f"📈 {model_name} 评估结果:")
        self.logger.info(f"  准确率: {accuracy:.4f}")
        self.logger.info(f"  精确率: {precision:.4f}")
        self.logger.info(f"  召回率: {recall:.4f}")
        self.logger.info(f"  F1分数: {f1:.4f}")
        if auc_score:
            self.logger.info(f"  AUC-ROC: {auc_score:.4f}")
        self.logger.info(f"  平均置信度: {avg_confidence:.4f} ± {std_confidence:.4f}")

        self.logger.info(f"  真实视频:")
        self.logger.info(f"    - 精确率: {precision_class[0]:.4f}")
        self.logger.info(f"    - 召回率: {recall_class[0]:.4f}")
        self.logger.info(f"    - 准确率: {class_accuracy[0]:.4f}")
        self.logger.info(f"    样本数: {class_total[0]}")

        self.logger.info(f"  伪造视频:")
        self.logger.info(f"    - 精确率: {precision_class[1]:.4f}")
        self.logger.info(f"    - 召回率: {recall_class[1]:.4f}")
        self.logger.info(f"    - 准确率: {class_accuracy[1]:.4f}")
        self.logger.info(f"    样本数: {class_total[1]}")

        self.logger.info(f"  混淆矩阵:")
        self.logger.info(f"    TN (真实->真实): {cm[0][0]}")
        self.logger.info(f"    FP (真实->伪造): {cm[0][1]}")
        self.logger.info(f"    FN (伪造->真实): {cm[1][0]}")
        self.logger.info(f"    TP (伪造->伪造): {cm[1][1]}")

        return {
            'model_name': model_name,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'auc_score': float(auc_score) if auc_score else None,
            'avg_confidence': float(avg_confidence),
            'std_confidence': float(std_confidence),
            'precision_class': [float(p) for p in precision_class],
            'recall_class': [float(r) for r in recall_class],
            'class_accuracy': [float(a) for a in class_accuracy],
            'confusion_matrix': cm.tolist(),
            'total_samples': len(labels),
            'real_samples': class_total[0],
            'fake_samples': class_total[1]
        }


def save_results_with_encoding_fix(results, config_info):
    """保存评估结果 - 修复中文乱码问题"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = "phase7_evaluation_results"
    os.makedirs(results_dir, exist_ok=True)

    # 创建汇总表格
    summary_data = []
    for model_name, metrics in results.items():
        summary_data.append({
            'Ranking': '',
            'Model_Name': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'F1_Score': f"{metrics['f1_score']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'AUC_ROC': f"{metrics['auc_score']:.4f}" if metrics['auc_score'] else 'N/A',
            'Avg_Confidence': f"{metrics['avg_confidence']:.4f}",
            'Real_Video_Recall': f"{metrics['recall_class'][0]:.4f}",
            'Real_Video_Accuracy': f"{metrics['class_accuracy'][0]:.4f}",
            'Fake_Video_Recall': f"{metrics['recall_class'][1]:.4f}",
            'Fake_Video_Accuracy': f"{metrics['class_accuracy'][1]:.4f}",
            'Total_Samples': metrics['total_samples'],
            'Real_Samples': metrics['real_samples'],
            'Fake_Samples': metrics['fake_samples']
        })

    # 按准确率排序
    df = pd.DataFrame(summary_data)
    if not df.empty:
        df = df.sort_values('Accuracy', ascending=False)
        df['Ranking'] = range(1, len(df) + 1)
        df = df[['Ranking', 'Model_Name', 'Accuracy', 'F1_Score', 'Recall', 'Precision', 'AUC_ROC', 'Avg_Confidence',
                 'Real_Video_Recall', 'Real_Video_Accuracy', 'Fake_Video_Recall', 'Fake_Video_Accuracy',
                 'Total_Samples', 'Real_Samples', 'Fake_Samples']]

    # 保存CSV - 使用UTF-8 with BOM解决Excel中文乱码
    csv_path = os.path.join(results_dir, f'models_ranking_{timestamp}.csv')

    # 方法1: 使用UTF-8 with BOM (推荐)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    # 方法2: 也可以使用GBK编码（适合Windows系统）
    # df.to_csv(csv_path, index=False, encoding='gbk')

    # 验证文件编码
    try:
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            content = f.read()
            print(f"✅ CSV文件已保存，使用UTF-8 with BOM编码，文件大小: {len(content)} 字符")
    except:
        print("⚠️  无法验证文件编码")

    # 保存JSON（UTF-8无BOM）
    json_path = os.path.join(results_dir, f'models_results_{timestamp}.json')

    final_results = {
        'config': config_info,
        'models': results,
        'summary': summary_data,
        'evaluation_time': timestamp,
        'note': '完整模型测试集评估结果（移除有问题的模型）'
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)

    return csv_path, json_path, df


def main():
    parser = argparse.ArgumentParser(description='阶段7：完整模型测试集评估（最终版）')
    parser.add_argument('--test_dir', type=str,
                        default='E:/python project/deepfake-video-detection/data/processed/splits',
                        help='测试集目录路径')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批次大小（建议2-4）')
    parser.add_argument('--max_frames', type=int, default=8,
                        help='每个视频的最大帧数')
    parser.add_argument('--skip_cache', action='store_true',
                        help='跳过光流缓存')
    args = parser.parse_args()

    logger = setup_logging()

    logger.info("=" * 80)
    logger.info("🎯 阶段7：完整模型测试集评估（最终版）")
    logger.info("📋 改进说明：")
    logger.info("  1. 移除有问题的多模态Focal Loss模型")
    logger.info("  2. 修复Excel中文乱码问题（使用UTF-8 with BOM）")
    logger.info("  3. 只评估5个性能可靠的模型")
    logger.info(f"📅 评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📁 测试集: {args.test_dir}")
    logger.info(f"⚙️  配置: 批次={args.batch_size}, 帧数={args.max_frames}")
    logger.info("📋 评估5个关键模型:")
    logger.info("  1. SimpleCNN最佳模型 (单模态RGB)")
    logger.info("  2. 多模态Transformer最佳模型 (原始)")
    logger.info("  3. 光流模型 (Focal Loss)")
    logger.info("  4. EfficientNet完整最佳模型 (来自phase5)")
    logger.info("  5. 高精度多模态Transformer模型 (96.63%)")
    logger.info("=" * 80)

    # 设备信息
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🖥️  设备: {device}")
    if torch.cuda.is_available():
        logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")

    try:
        # 1. 加载测试数据
        logger.info("\n1. 加载测试数据集...")
        test_dataset = TestDataset(
            test_dir=args.test_dir,
            max_frames=args.max_frames,
            frame_size=224
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=multimodal_collate_fn,
            num_workers=0
        )

        logger.info(f"✅ 测试集: {len(test_dataset)} 样本, {len(test_loader)} 批次")

        # 2. 加载模型
        logger.info("\n2. 加载模型...")
        model_loader = ModelLoader(logger)

        # 获取要加载的模型列表
        model_infos = model_loader.load_model_info()
        logger.info(f"📋 找到 {len(model_infos)} 个模型")

        # 实际加载模型
        loaded_models = []
        for model_info in model_infos:
            loaded_model = model_loader.load_model(model_info)
            if loaded_model:
                loaded_models.append(loaded_model)
                logger.info(f"✅ {model_info['name']} 加载成功")
            else:
                logger.error(f"❌ {model_info['name']} 加载失败")

        if not loaded_models:
            logger.error("❌ 没有成功加载任何模型")
            return

        logger.info(f"📊 成功加载 {len(loaded_models)} 个模型")

        # 3. 评估模型
        logger.info("\n3. 评估模型性能...")
        evaluator = ModelEvaluator(device, logger)
        results = {}

        for model_info in loaded_models:
            try:
                metrics = evaluator.evaluate(model_info, test_loader)
                if metrics:
                    results[model_info['name']] = metrics
                    logger.info(f"✅ {model_info['name']} 评估完成")
                else:
                    logger.error(f"❌ {model_info['name']} 评估失败")
            except Exception as e:
                logger.error(f"❌ {model_info['name']} 评估失败: {str(e)[:200]}")
                import traceback
                logger.error(traceback.format_exc())

        if not results:
            logger.error("❌ 没有成功的评估结果")
            return

        # 4. 保存结果（使用修复编码的版本）
        logger.info("\n4. 保存评估结果...")
        config_info = {
            'test_dir': args.test_dir,
            'batch_size': args.batch_size,
            'max_frames': args.max_frames,
            'skip_cache': args.skip_cache,
            'evaluated_models': len(results),
            'device': str(device),
            'timestamp': datetime.now().isoformat()
        }

        csv_path, json_path, ranking_df = save_results_with_encoding_fix(results, config_info)

        # 5. 输出最终报告
        logger.info("\n" + "=" * 80)
        logger.info("🏆 模型评估完成！")
        logger.info(f"📊 评估了 {len(results)} 个模型")

        # 找出最佳模型
        if results:
            best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
            worst_model = min(results.items(), key=lambda x: x[1]['accuracy'])

            logger.info(f"\n🌟 最佳模型: {best_model[0]}")
            logger.info(f"  准确率: {best_model[1]['accuracy']:.4f}")
            logger.info(f"  F1分数: {best_model[1]['f1_score']:.4f}")
            logger.info(f"  召回率: {best_model[1]['recall']:.4f}")

            logger.info(f"\n⚠️  最差模型: {worst_model[0]}")
            logger.info(f"  准确率: {worst_model[1]['accuracy']:.4f}")

            logger.info(f"\n📁 结果文件:")
            logger.info(f"  📄 详细结果: {json_path}")
            logger.info(f"  📊 排名表格: {csv_path}")
            logger.info(f"  📝 CSV编码: UTF-8 with BOM (解决Excel中文乱码)")

        # 打印排名表
        print("\n" + "=" * 120)
        print("🏆 模型测试集性能排名（按准确率降序）")
        print("=" * 120)
        if not ranking_df.empty:
            print(ranking_df.to_string(index=False))
        else:
            print("没有评估结果")
        print("=" * 120)

        # 打印关键指标对比
        print("\n📊 关键指标对比:")
        print("=" * 100)
        print(f"{'模型名称':<30} {'准确率':<8} {'F1分数':<8} {'召回率':<8} {'AUC-ROC':<8} {'置信度':<8}")
        print("-" * 100)
        for model_name, metrics in sorted(results.items(),
                                          key=lambda x: x[1]['accuracy'], reverse=True):
            auc_str = f"{metrics['auc_score']:.4f}" if metrics['auc_score'] else 'N/A'
            confidence = f"{metrics['avg_confidence']:.4f}"
            print(f"{model_name:<30} {metrics['accuracy']:.4f}  {metrics['f1_score']:.4f}  "
                  f"{metrics['recall']:.4f}  {auc_str:<8} {confidence:<8}")
        print("=" * 100)

        # 打印混淆矩阵汇总
        print("\n📊 混淆矩阵汇总:")
        print("=" * 70)
        print(f"{'模型名称':<30} {'TN':<6} {'FP':<6} {'FN':<6} {'TP':<6}")
        print("-" * 70)
        for model_name, metrics in sorted(results.items(),
                                          key=lambda x: x[1]['accuracy'], reverse=True):
            cm = metrics['confusion_matrix']
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            print(f"{model_name:<30} {tn:<6} {fp:<6} {fn:<6} {tp:<6}")
        print("=" * 70)

        # 性能分析
        print("\n📈 性能分析:")
        print("=" * 80)
        if len(results) >= 2:
            accuracies = [m['accuracy'] for m in results.values()]
            avg_accuracy = np.mean(accuracies)
            std_accuracy = np.std(accuracies)
            print(f"平均准确率: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
            print(f"最佳与最差差距: {best_model[1]['accuracy'] - worst_model[1]['accuracy']:.4f}")

            # 性能等级
            print("\n🏅 性能等级:")
            for model_name, metrics in sorted(results.items(),
                                              key=lambda x: x[1]['accuracy'], reverse=True):
                acc = metrics['accuracy']
                if acc >= 0.95:
                    grade = "卓越 (A+)"
                elif acc >= 0.90:
                    grade = "优秀 (A)"
                elif acc >= 0.85:
                    grade = "良好 (B)"
                elif acc >= 0.80:
                    grade = "中等 (C)"
                else:
                    grade = "需改进 (D)"
                print(f"  {model_name:<30}: {acc:.4f} - {grade}")

    except Exception as e:
        logger.error(f"❌ 评估过程中出错: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

    finally:
        # 清理内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("🧹 清理完成")


if __name__ == "__main__":
    main()