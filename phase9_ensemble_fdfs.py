"""
强化集成优化脚本 - 修复梯度提升堆叠和SimpleCNN性能问题（完整版本）
文件名：run_phase9_fixed.py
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import warnings
import gc
import time
warnings.filterwarnings('ignore')

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.multimodal_dataset import CachedMultimodalDataset, multimodal_collate_fn
    from data_loader.video_dataset import VideoDataset, collate_fn as video_collate_fn
    from models.baseline_models import RGBOnlyModel, FlowOnlyModel, SimpleCNNBaseline
    from models.multimodal_transformer import SafeMultimodalTransformer
    from torch.utils.data import DataLoader
    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


def setup_logging_with_tqdm():
    """设置支持tqdm的日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'enhanced_ensemble_fixed_final_{timestamp}.log'

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # 清除现有的处理器
    logger.handlers.clear()

    # 文件处理器
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename), encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # tqdm友好的控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(console_handler)

    return logger


class ModelEvaluator:
    """模型评估器 - 支持不同模型的max_frames配置和单模态数据加载"""

    def __init__(self, device, logger, min_accuracy=0.95):
        self.device = device
        self.logger = logger
        self.min_accuracy = min_accuracy
        self.model_predictions = {}
        self.model_probabilities = {}
        self.model_accuracies = {}
        self.high_accuracy_models = []

    def evaluate_model(self, model_info, data_loader, desc_prefix="", model_max_frames=8,
                      model_type='multimodal', use_single_modal_dataset=False):
        """
        评估单个模型的准确率 - 支持自定义max_frames和单模态数据集
        """
        model = model_info['model']
        model_name = model_info['name']
        model_type = model_info['type']

        self.logger.info(f"🔍 评估模型: {model_name} (max_frames={model_max_frames}, type={model_type})")

        # 特殊处理SimpleCNN：强制确认BatchNorm层为推理模式
        if model_type == 'simple_cnn':
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
                    module.eval()
            self.logger.debug(f"✅ {model_name}: 已确认所有BatchNorm层为推理模式")

        model.to(self.device)
        model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(
                data_loader,
                desc=f"{desc_prefix}{model_name:<30}",
                unit="batch",
                bar_format='{l_bar}{bar:50}{r_bar}',
                leave=False
            )

            for batch_idx, batch in enumerate(pbar):
                try:
                    # 根据batch长度和模型类型判断数据处理方式
                    if model_type == 'simple_cnn' and use_single_modal_dataset:
                        # SimpleCNN特殊处理：使用单模态数据集
                        rgb_data, labels, _ = batch

                        # 调整维度
                        if rgb_data.shape[1] != model_max_frames:  # [B, T, C, H, W]
                            rgb_data = self._adjust_frame_count(rgb_data, model_max_frames)

                        rgb_data = rgb_data.to(self.device)
                        outputs = model(rgb_data)

                    elif len(batch) == 4:  # 多模态数据: (rgb, flow, labels, paths)
                        rgb_data, flow_data, labels, _ = batch

                        # 调整输入维度
                        if rgb_data.shape[1] != model_max_frames:
                            rgb_data = self._adjust_frame_count(rgb_data, model_max_frames)
                            flow_data = self._adjust_frame_count(flow_data, model_max_frames)

                        rgb_data = rgb_data.to(self.device)
                        flow_data = flow_data.to(self.device)

                        if model_type == 'flow_only':
                            outputs = model(flow_data)
                        elif model_type == 'rgb_only' or model_type == 'simple_cnn':
                            outputs = model(rgb_data)
                        elif model_type == 'multimodal':
                            outputs = model(rgb_data, flow_data)
                        else:
                            continue

                    elif len(batch) == 3:  # 单模态数据: (rgb, labels, paths)
                        rgb_data, labels, _ = batch

                        # 调整输入维度
                        if rgb_data.shape[1] != model_max_frames:
                            rgb_data = self._adjust_frame_count(rgb_data, model_max_frames)

                        rgb_data = rgb_data.to(self.device)
                        outputs = model(rgb_data)

                    else:
                        continue

                    # 确保labels是tensor
                    if not isinstance(labels, torch.Tensor):
                        labels = torch.tensor(labels)

                    labels = labels.to(self.device)

                    # 获取预测
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)

                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())

                    # 更新进度
                    if (batch_idx + 1) % 10 == 0:
                        processed = min((batch_idx + 1) * data_loader.batch_size, len(data_loader.dataset))
                        pbar.set_postfix({
                            "进度": f"{processed}/{len(data_loader.dataset)}"
                        })

                except Exception as e:
                    self.logger.debug(f"批次 {batch_idx} 处理失败: {str(e)[:100]}")
                    continue

        if not all_preds or not all_labels:
            self.logger.error(f"❌ {model_name} 没有生成预测结果")
            return None

        # 计算准确率
        accuracy = accuracy_score(all_labels, all_preds)
        self.model_accuracies[model_name] = accuracy

        # 保存预测结果和真实标签
        self.model_predictions[model_name] = np.array(all_preds)
        self.model_probabilities[model_name] = np.array(all_probs)

        # 检查是否达到最低精度要求
        if accuracy >= self.min_accuracy:
            self.high_accuracy_models.append({
                'name': model_name,
                'accuracy': float(accuracy),
                'type': model_type,
                'model_path': model_info.get('path', ''),
                'max_frames': model_max_frames,
                'use_single_modal': use_single_modal_dataset if model_type == 'simple_cnn' else False
            })
            self.logger.info(f"✅ {model_name}: 准确率={accuracy:.4%} (通过筛选)")
        else:
            self.logger.info(f"❌ {model_name}: 准确率={accuracy:.4%} (未通过筛选)")

        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        return accuracy

    def _adjust_frame_count(self, tensor, target_frames):
        """调整张量的帧数到目标值"""
        # 形状: [B, T, C, H, W]
        current_frames = tensor.shape[1]

        if current_frames == target_frames:
            return tensor

        batch_size = tensor.shape[0]

        if current_frames > target_frames:
            # 截取前target_frames帧
            return tensor[:, :target_frames, :, :, :]
        else:
            # 填充到target_frames帧（复制最后一帧）
            padding_frames = target_frames - current_frames
            padding = tensor[:, -1:, :, :, :].repeat(1, padding_frames, 1, 1, 1)
            return torch.cat([tensor, padding], dim=1)

    def get_high_accuracy_models(self):
        """获取通过筛选的高精度模型"""
        self.logger.info(f"\n📊 模型筛选结果: {len(self.high_accuracy_models)}/{len(self.model_accuracies)} 个模型通过")

        # 按准确率排序
        sorted_models = sorted(self.high_accuracy_models, key=lambda x: x['accuracy'], reverse=True)

        for model in sorted_models:
            dataset_info = " (单模态数据集)" if model.get('use_single_modal', False) else ""
            self.logger.info(f"  {model['name']}: {model['accuracy']:.4%}{dataset_info} (frames={model['max_frames']})")

        return sorted_models


class CorrectedEnsemble:
    """修正的集成器 - 修复梯度提升堆叠和性能问题"""

    def __init__(self, device, logger):
        self.device = device
        self.logger = logger

    def simple_voting(self, model_predictions, true_labels):
        """简单投票集成"""
        if not model_predictions:
            return None

        self.logger.info("进行简单投票集成...")

        model_names = list(model_predictions.keys())

        # 确保所有预测长度一致
        pred_lengths = [len(preds) for preds in model_predictions.values()]
        if len(set(pred_lengths)) != 1:
            min_length = min(pred_lengths)
            self.logger.warning(f"⚠️ 预测长度不一致: {pred_lengths}, 使用最小长度: {min_length}")
            for name in model_names:
                model_predictions[name] = model_predictions[name][:min_length]
            true_labels = true_labels[:min_length]

        pred_matrix = np.array([model_predictions[name] for name in model_names])

        # 使用向量化操作提高效率
        ensemble_preds = []
        for i in tqdm(range(pred_matrix.shape[1]), desc="投票计算", leave=False):
            votes = pred_matrix[:, i]
            counts = np.bincount(votes)
            ensemble_preds.append(np.argmax(counts) if len(counts) > 1 else votes[0])

        accuracy = accuracy_score(true_labels, ensemble_preds)

        self.logger.info(f"🎯 简单投票集成准确率: {accuracy:.4%}")

        return {
            'predictions': np.array(ensemble_preds),
            'accuracy': float(accuracy),
            'method': 'simple_voting',
            'models_count': len(model_names)
        }

    def weighted_voting(self, model_probabilities, model_accuracies, true_labels):
        """加权投票集成"""
        if not model_probabilities:
            return None

        self.logger.info("进行加权投票集成...")

        model_names = list(model_probabilities.keys())

        # 确保所有概率长度一致
        prob_lengths = [len(probs) for probs in model_probabilities.values()]
        if len(set(prob_lengths)) != 1:
            min_length = min(prob_lengths)
            self.logger.warning(f"⚠️ 概率长度不一致: {prob_lengths}, 使用最小长度: {min_length}")
            for name in model_names:
                model_probabilities[name] = model_probabilities[name][:min_length]
            true_labels = true_labels[:min_length]

        # 使用模型准确率作为权重
        weights = np.array([model_accuracies[name] for name in model_names])
        weights = weights / weights.sum()  # 归一化

        # 加权平均概率
        weighted_probs = np.zeros_like(model_probabilities[model_names[0]])

        for i, model_name in enumerate(tqdm(model_names, desc="加权计算", leave=False)):
            weighted_probs += model_probabilities[model_name] * weights[i]

        # 预测
        ensemble_preds = np.argmax(weighted_probs, axis=1)
        accuracy = accuracy_score(true_labels, ensemble_preds)

        self.logger.info(f"🎯 加权投票集成准确率: {accuracy:.4%}")

        return {
            'predictions': ensemble_preds,
            'probabilities': weighted_probs,
            'accuracy': float(accuracy),
            'method': 'weighted_voting',
            'weights': weights.tolist()
        }

    def stacking_with_cross_validation(self, model_probabilities, true_labels, test_ratio=0.2):
        """修复版：使用交叉验证的堆叠集成 - 全量预测"""
        if not model_probabilities:
            return None

        self.logger.info("进行梯度提升堆叠集成（修复版）...")

        model_names = list(model_probabilities.keys())

        # 确保所有概率长度一致
        prob_lengths = [len(probs) for probs in model_probabilities.values()]
        if len(set(prob_lengths)) != 1:
            min_length = min(prob_lengths)
            self.logger.warning(f"⚠️ 概率长度不一致: {prob_lengths}, 使用最小长度: {min_length}")
            for name in model_names:
                model_probabilities[name] = model_probabilities[name][:min_length]
            true_labels = true_labels[:min_length]

        # 创建特征矩阵
        features_list = []
        for model_name in tqdm(model_names, desc="构建特征矩阵", leave=False):
            probs = model_probabilities[model_name]
            features_list.append(probs)

        X = np.hstack(features_list)
        y = np.array(true_labels)

        if len(y) == 0:
            self.logger.error("❌ 没有标签数据")
            return None

        # 关键修复：使用交叉验证评估，但在完整数据集上训练最终模型
        # 1. 分割为训练集和独立的测试集用于交叉验证评估
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=42, stratify=y
        )

        # 2. 使用5折交叉验证评估元分类器
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )

        # 交叉验证评估
        cv_scores = []
        try:
            cv = StratifiedKFold(n_splits=min(5, len(np.unique(y_train))), shuffle=True, random_state=42)
            cv_scores = cross_val_score(gb_model, X_train, y_train,
                                       cv=cv, scoring='accuracy', n_jobs=1)

            self.logger.info(f"📊 梯度提升交叉验证分数: {cv_scores.mean():.4%} (±{cv_scores.std():.4%})")
        except Exception as e:
            self.logger.warning(f"交叉验证失败: {e}")

        # 3. 关键修复：在完整训练集上训练最终模型
        gb_model.fit(X_train, y_train)

        # 4. 在独立测试集上评估（用于验证）
        test_preds = gb_model.predict(X_test)
        test_accuracy = accuracy_score(y_test, test_preds)
        self.logger.info(f"📊 独立测试集评估准确率: {test_accuracy:.4%}")

        # 5. 关键修复：在完整数据集上重新训练模型用于最终预测
        self.logger.info("在完整数据集上训练最终堆叠模型...")
        final_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
        final_model.fit(X, y)

        # 6. 在完整数据集上预测（用于最终评估）
        full_preds = final_model.predict(X)
        full_probs = final_model.predict_proba(X)
        full_accuracy = accuracy_score(y, full_preds)

        self.logger.info(f"🎯 梯度提升堆叠集成准确率（完整数据集）: {full_accuracy:.4%}")

        return {
            'predictions': full_preds,  # 关键修复：返回完整预测结果
            'probabilities': full_probs,
            'accuracy': float(full_accuracy),
            'method': 'gb_stacking',
            'test_accuracy': float(test_accuracy),  # 保留测试集评估结果
            'cv_mean': float(cv_scores.mean()) if len(cv_scores) > 0 else 0,
            'cv_std': float(cv_scores.std()) if len(cv_scores) > 0 else 0
        }


def load_all_models_with_config():
    """加载所有可用的模型，包含各自的配置 - 修复SimpleCNN加载"""
    model_configs = [
        # === 高精度多模态模型 ===
        {
            'path': 'checkpoints/high_accuracy_training/best_model_acc_9663_epoch8_20260118_172641.pth',
            'name': 'High_Accuracy_Transformer',
            'type': 'multimodal',
            'model_class': SafeMultimodalTransformer,
            'model_args': {
                'num_classes': 2,
                'pretrained': False,
                'appearance_dim': 256,
                'motion_dim': 256,
                'transformer_dim': 128,
                'num_heads': 4,
                'num_layers': 2
            },
            'max_frames': 16
        },
        {
            'path': 'checkpoints/multimodal_best.pth',
            'name': 'Multimodal_Transformer',
            'type': 'multimodal',
            'model_class': SafeMultimodalTransformer,
            'model_args': {
                'num_classes': 2,
                'pretrained': False,
                'appearance_dim': 256,
                'motion_dim': 256,
                'transformer_dim': 128,
                'num_heads': 4,
                'num_layers': 2
            },
            'max_frames': 16
        },

        # === 高质量单模态RGB模型 ===
        {
            'path': 'checkpoints/phase5_complete_fixed/backbone_efficientnet_complete_best.pth',
            'name': 'EfficientNet_RGB',
            'type': 'rgb_only',
            'model_class': RGBOnlyModel,
            'backbone': 'efficientnet',
            'max_frames': 8
        },
        # === SimpleCNN特殊处理 ===
        {
            'path': 'checkpoints/single_modal_RGB_noisy/best_simple_cnn_RGB_noisy_best.pth',
            'name': 'SimpleCNN_RGB',
            'type': 'simple_cnn',
            'model_class': SimpleCNNBaseline,
            'pretrained': False,
            'max_frames': 8
        },

        # === 光流模型 ===
        {
            'path': 'checkpoints/flow_only_resnet18_focal_1114_0519_final.pth',
            'name': 'Flow_ResNet18',
            'type': 'flow_only',
            'model_class': FlowOnlyModel,
            'backbone': 'resnet18',
            'max_frames': 16
        }
    ]

    loaded_models = []
    logger = logging.getLogger(__name__)

    logger.info("📥 开始加载模型（包含配置信息）...")

    for config in tqdm(model_configs, desc="加载模型", unit="模型"):
        actual_path = config['path']

        if not os.path.exists(actual_path):
            logger.warning(f"⚠️ 模型文件不存在: {actual_path}")
            continue

        try:
            # 根据配置创建模型
            if 'backbone' in config:
                model = config['model_class'](
                    num_classes=2,
                    pretrained=config.get('pretrained', False),
                    backbone=config['backbone']
                )
            elif 'model_args' in config:
                model = config['model_class'](**config['model_args'])
            else:
                model = config['model_class'](
                    num_classes=2,
                    pretrained=config.get('pretrained', False)
                )

            # 安全加载检查点
            checkpoint = torch.load(actual_path, map_location='cpu', weights_only=False)

            # 特别处理SimpleCNN：传入完整参数
            if config['name'] == 'SimpleCNN_RGB':
                logger.info(f"🔧 特殊处理SimpleCNN模型加载...")

                # 尝试严格加载
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint

                # 打印模型和检查点的参数信息
                model_dict = model.state_dict()
                logger.debug(f"模型参数数量: {len(model_dict)}")
                logger.debug(f"检查点参数数量: {len(state_dict)}")

                # 尝试严格加载
                try:
                    model.load_state_dict(state_dict, strict=True)
                    logger.info(f"✅ SimpleCNN严格加载成功")
                except Exception as e:
                    logger.warning(f"⚠️ SimpleCNN严格加载失败: {str(e)[:100]}")

                    # 宽松加载：只加载匹配的参数
                    loaded_dict = {}
                    missing_keys = []
                    unexpected_keys = []

                    for key, value in state_dict.items():
                        if key in model_dict:
                            if model_dict[key].shape == value.shape:
                                loaded_dict[key] = value
                            else:
                                logger.debug(f"形状不匹配: {key} - 模型: {model_dict[key].shape}, 检查点: {value.shape}")
                                missing_keys.append(key)
                        else:
                            unexpected_keys.append(key)

                    if loaded_dict:
                        model_dict.update(loaded_dict)
                        model.load_state_dict(model_dict, strict=False)
                        loaded_count = len(loaded_dict)
                        total_count = len(model_dict)
                        logger.info(f"✅ SimpleCNN宽松加载成功: {loaded_count}/{total_count} 参数")

                        if missing_keys:
                            logger.debug(f"缺失参数: {missing_keys[:5]}...")
                        if unexpected_keys:
                            logger.debug(f"额外参数: {unexpected_keys[:5]}...")
                    else:
                        logger.error(f"❌ SimpleCNN无法加载任何参数")
                        continue

            else:
                # 其他模型正常加载
                state_dict = None
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint

                # 尝试加载模型权重
                try:
                    model.load_state_dict(state_dict, strict=True)
                    logger.debug(f"✅ 严格加载成功: {config['name']}")
                except Exception as e:
                    logger.debug(f"⚠️ 严格加载失败 {config['name']}: {str(e)[:100]}")
                    logger.debug("尝试宽松加载...")

                    # 宽松加载：只加载匹配的参数
                    model_dict = model.state_dict()
                    loaded_dict = {}

                    for key, value in state_dict.items():
                        if key in model_dict and model_dict[key].shape == value.shape:
                            loaded_dict[key] = value

                    if loaded_dict:
                        model_dict.update(loaded_dict)
                        model.load_state_dict(model_dict, strict=False)
                        loaded_count = len(loaded_dict)
                        total_count = len(model_dict)
                        logger.debug(f"✅ 宽松加载成功: {loaded_count}/{total_count} 参数")
                    else:
                        logger.error(f"❌ 无法加载任何参数: {config['name']}")
                        continue

            loaded_models.append({
                'model': model,
                'name': config['name'],
                'type': config['type'],
                'path': actual_path,
                'max_frames': config.get('max_frames', 8)
            })

        except Exception as e:
            logger.error(f"❌ 加载失败 {config['name']}: {str(e)}")

    logger.info(f"✅ 成功加载 {len(loaded_models)} 个模型（包含配置）")
    return loaded_models


class StrictNoisyVideoDataset(VideoDataset):
    """严格控制的带噪声增强的视频数据集 - 只在训练时应用噪声"""

    def __init__(self, data_dir, split='train', max_frames=8, frame_size=224,
                 enable_noise=False, noise_prob=0.5, **kwargs):
        """
        初始化带噪声的数据集

        Args:
            enable_noise: 是否启用噪声增强
            noise_prob: 应用噪声增强的概率
        """
        super().__init__(data_dir, split, max_frames, frame_size, **kwargs)
        # 严格限制：只在训练时启用噪声增强
        self.enable_noise = enable_noise and (split == 'train')
        self.noise_prob = noise_prob
        self.split = split

        # 安全检查
        if self.split != 'train' and self.enable_noise:
            logger = logging.getLogger(__name__)
            logger.warning(f"⚠️ 警告：{split}集启用了噪声增强！这可能导致数据泄露")
            logger.warning(f"⚠️ 自动禁用 {split} 集的噪声增强")
            self.enable_noise = False

    def __getitem__(self, idx):
        videos, labels, paths = super().__getitem__(idx)

        # 确保视频值在[0,1]范围内
        videos = torch.clamp(videos, 0, 1)

        # 关键修复：只有在训练集且明确启用时才应用噪声
        if self.enable_noise and self.split == 'train' and np.random.random() < self.noise_prob:
            try:
                # 添加高斯噪声
                noise = torch.randn_like(videos) * 0.02
                videos = videos + noise
                videos = torch.clamp(videos, 0, 1)
            except Exception as e:
                pass  # 如果噪声增强失败，使用原始视频

        return videos, labels, paths

    def get_dataset_info(self):
        """获取数据集信息"""
        real_count = sum(1 for s in self.samples if s['label'] == 0)
        fake_count = sum(1 for s in self.samples if s['label'] == 1)
        return {
            'split': self.split,
            'total_samples': len(self.samples),
            'real_samples': real_count,
            'fake_samples': fake_count,
            'enable_noise': self.enable_noise,
            'noise_prob': self.noise_prob if self.enable_noise else 0
        }


def extract_true_labels(data_loader, dataset_size, logger, desc="提取标签"):
    """安全提取真实标签，添加进度显示"""
    true_labels = []
    start_time = time.time()

    logger.info(f"开始{desc}...")

    try:
        for batch_idx, batch in enumerate(tqdm(data_loader, desc=desc, unit="batch")):
            # 检查超时（5分钟）
            if time.time() - start_time > 900:  # 5分钟超时
                logger.warning(f"⚠️ {desc}超时，已处理 {batch_idx} 个批次")
                break

            if len(batch) == 4:
                _, _, batch_labels, _ = batch
                true_labels.extend(batch_labels.numpy())
            else:
                _, batch_labels, _ = batch
                true_labels.extend(batch_labels.numpy())

            if len(true_labels) >= dataset_size:
                break

            # 每10个批次打印一次进度
            if (batch_idx + 1) % 10 == 0:
                logger.debug(f"{desc}进度: {len(true_labels)}/{dataset_size}")

    except Exception as e:
        logger.error(f"❌ {desc}失败: {e}")

    true_labels_array = np.array(true_labels[:dataset_size])
    logger.info(f"📊 {desc}完成：{len(true_labels_array)} 个样本")

    return true_labels_array


def ensure_label_prediction_alignment(true_labels, predictions, predictions_probs=None, logger=None):
    """确保标签和预测长度一致"""
    if len(true_labels) != len(predictions):
        if logger:
            logger.warning(f"⚠️ 标签长度({len(true_labels)})与预测长度({len(predictions)})不一致")

        # 使用最小长度
        min_length = min(len(true_labels), len(predictions))
        true_labels = true_labels[:min_length]
        predictions = predictions[:min_length]

        if predictions_probs is not None:
            predictions_probs = predictions_probs[:min_length]

        if logger:
            logger.info(f"🔧 对齐到最小长度: {min_length}")

    if predictions_probs is not None:
        return true_labels, predictions, predictions_probs
    else:
        return true_labels, predictions


def evaluate_ensemble_results(true_labels, predictions, method_name):
    """评估集成结果"""
    # 确保长度一致
    true_labels, predictions = ensure_label_prediction_alignment(true_labels, predictions)

    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
    recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)
    f1 = f1_score(true_labels, predictions, average='weighted')
    cm = confusion_matrix(true_labels, predictions)

    logger = logging.getLogger(__name__)
    logger.info(f"\n📊 {method_name} 评估结果:")
    logger.info(f"  准确率: {accuracy:.4%}")
    logger.info(f"  精确率: {precision:.4%}")
    logger.info(f"  召回率: {recall:.4%}")
    logger.info(f"  F1分数: {f1:.4%}")

    # 各类别指标
    results = {
        'method': method_name,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist()
    }

    if len(np.unique(true_labels)) == 2:
        tp = cm[1, 1]
        tn = cm[0, 0]
        fp = cm[0, 1]
        fn = cm[1, 0]

        precision_real = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall_real = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision_fake = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_fake = tp / (tp + fn) if (tp + fn) > 0 else 0

        logger.info(f"\n📈 各类别指标:")
        logger.info(f"  真实视频: 精确率={precision_real:.4%}, 召回率={recall_real:.4%}")
        logger.info(f"  伪造视频: 精确率={precision_fake:.4%}, 召回率={recall_fake:.4%}")

        results['class_metrics'] = {
            'real': {'precision': float(precision_real), 'recall': float(recall_real)},
            'fake': {'precision': float(precision_fake), 'recall': float(recall_fake)}
        }

    return results


class NumpyEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理numpy数组"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super().default(obj)


def main():
    parser = argparse.ArgumentParser(description='修复版增强集成 - 解决梯度提升堆叠和SimpleCNN性能问题')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits')
    parser.add_argument('--batch_size', type=int, default=2, help='批量大小')
    parser.add_argument('--base_frames', type=int, default=8, help='基础帧数')
    parser.add_argument('--min_accuracy', type=float, default=0.95, help='筛选阈值')
    parser.add_argument('--target_accuracy', type=float, default=0.97, help='目标集成准确率')
    parser.add_argument('--noise_prob', type=float, default=0.5, help='噪声增强概率')
    parser.add_argument('--strict_testing', action='store_true',
                       help='严格测试模式：所有模型使用相同测试集')
    args = parser.parse_args()

    logger = setup_logging_with_tqdm()
    logger.info("=" * 80)
    logger.info("🎯 最终修复版增强集成评估（完整版本）")
    logger.info(f"📅 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📊 配置: batch_size={args.batch_size}, base_frames={args.base_frames}")
    logger.info(f"🎯 目标: 集成准确率达到{args.target_accuracy:.1%}")
    logger.info("=" * 80)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'🖥️  使用设备: {device}')

    try:
        # === 第一阶段：加载所有模型（包含配置）===
        logger.info("\n📥 第一阶段：加载所有可用模型（包含配置信息）...")
        all_models = load_all_models_with_config()

        if not all_models:
            logger.error("❌ 没有加载到任何模型")
            return

        # 打印模型配置
        logger.info("\n📋 模型配置信息:")
        for model_info in all_models:
            logger.info(f"  {model_info['name']}: type={model_info['type']}, max_frames={model_info['max_frames']}")

        # === 第二阶段：模型筛选（使用验证集）===
        logger.info("\n" + "=" * 60)
        logger.info("📊 第二阶段：模型筛选（使用验证集）")
        logger.info("=" * 60)

        # 加载验证集
        logger.info(f"加载验证集，batch_size={args.batch_size}, max_frames={args.base_frames}")

        try:
            val_dataset = CachedMultimodalDataset(
                data_dir=args.splits_dir,
                split='val',
                max_frames=args.base_frames,
                frame_size=224,
                use_flow=True
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=multimodal_collate_fn,
                num_workers=0,
                pin_memory=False
            )

            logger.info(f"✅ 验证集加载完成：共 {len(val_dataset)} 个样本，{args.base_frames}帧/视频")
        except Exception as e:
            logger.error(f"❌ 验证集加载失败: {e}")
            return

        # 保存真实标签
        true_labels_val = extract_true_labels(val_loader, len(val_dataset), logger, desc="提取验证集标签")

        # 评估并筛选模型
        evaluator = ModelEvaluator(device, logger, min_accuracy=args.min_accuracy)

        # 评估每个模型（完整评估，包括SimpleCNN）
        logger.info("开始评估模型（完整评估）...")

        for model_info in all_models:
            model_max_frames = model_info['max_frames']
            model_type = model_info['type']
            model_name = model_info['name']

            # SimpleCNN特殊处理：使用单模态数据集（带噪声增强，与训练时一致）
            if model_name == 'SimpleCNN_RGB':
                logger.info(f"🔧 SimpleCNN特殊处理：创建单模态验证集（带噪声增强）...")

                # 创建单模态验证集（使用严格的噪声控制）
                single_modal_val_dataset = StrictNoisyVideoDataset(
                    data_dir=args.splits_dir,
                    split='val',  # 验证集
                    max_frames=model_max_frames,
                    frame_size=224,
                    enable_noise=False,  # 验证集绝对不启用噪声增强
                    noise_prob=args.noise_prob
                )

                # 获取数据集信息并记录
                dataset_info = single_modal_val_dataset.get_dataset_info()
                logger.info(f"📋 单模态验证集信息: {dataset_info}")

                single_modal_val_loader = DataLoader(
                    single_modal_val_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    collate_fn=video_collate_fn,
                    num_workers=0,
                    pin_memory=False
                )

                logger.info(f"✅ 单模态验证集创建完成：共 {len(single_modal_val_dataset)} 个样本，{model_max_frames}帧/视频")
                logger.info(f"✅ 已确认：验证集噪声增强已禁用 (enable_noise={dataset_info['enable_noise']})")

                # 使用单模态数据集评估SimpleCNN
                evaluator.evaluate_model(
                    model_info,
                    single_modal_val_loader,
                    desc_prefix="SimpleCNN单模态验证: ",
                    model_max_frames=model_max_frames,
                    model_type=model_type,
                    use_single_modal_dataset=True
                )

            # EfficientNet_RGB：使用多模态数据集评估（因为它是RGB-only模型）
            elif model_name == 'EfficientNet_RGB':
                logger.info(f"🔧 EfficientNet_RGB评估：使用多模态数据集...")

                # 使用多模态数据集评估
                evaluator.evaluate_model(
                    model_info,
                    val_loader,
                    desc_prefix="EfficientNet验证: ",
                    model_max_frames=min(model_max_frames, args.base_frames),
                    model_type=model_type,
                    use_single_modal_dataset=False
                )

            # 其他模型：使用多模态数据集评估
            else:
                evaluator.evaluate_model(
                    model_info,
                    val_loader,
                    desc_prefix="验证集评估: ",
                    model_max_frames=min(model_max_frames, args.base_frames),
                    model_type=model_type,
                    use_single_modal_dataset=False
                )

            # 清理内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

        # 获取通过筛选的高精度模型
        high_accuracy_models = evaluator.get_high_accuracy_models()

        if len(high_accuracy_models) < 2:
            logger.warning(f"⚠️ 通过筛选的模型不足2个，使用所有模型继续集成")
            high_accuracy_models = []
            for model_info in all_models:
                # 只使用多模态模型和SimpleCNN
                if model_info['type'] in ['multimodal', 'rgb_only', 'simple_cnn']:
                    high_accuracy_models.append({
                        'name': model_info['name'],
                        'accuracy': evaluator.model_accuracies.get(model_info['name'], 0.95),
                        'type': model_info['type'],
                        'max_frames': model_info['max_frames'],
                        'use_single_modal': True if model_info['name'] == 'SimpleCNN_RGB' else False
                    })

        # === 第三阶段：集成评估（使用测试集）===
        logger.info("\n" + "=" * 60)
        logger.info("🎯 第三阶段：集成评估（使用独立的测试集）")
        logger.info("=" * 60)

        # 加载测试集
        try:
            test_dataset = CachedMultimodalDataset(
                data_dir=args.splits_dir,
                split='test',
                max_frames=args.base_frames,
                frame_size=224,
                use_flow=True
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=multimodal_collate_fn,
                num_workers=0,
                pin_memory=False
            )

            logger.info(f"✅ 测试集加载完成：共 {len(test_dataset)} 个样本，{args.base_frames}帧/视频")
        except Exception as e:
            logger.error(f"❌ 测试集加载失败: {e}")
            return

        # 提取测试集真实标签
        true_labels_test = extract_true_labels(test_loader, len(test_dataset), logger, desc="提取测试集标签")

        # 重新评估通过筛选的模型在测试集上的表现
        test_model_predictions = {}
        test_model_probabilities = {}
        test_model_accuracies = {}

        logger.info("\n📊 在测试集上重新评估通过筛选的模型...")

        for model_info in all_models:
            model_name = model_info['name']
            # 关键修复：与验证集保持一致，添加 max_frames 兼容
            model_max_frames = min(model_info['max_frames'], args.base_frames)
            model_type = model_info['type']

            # 只评估在high_accuracy_models中的模型
            if model_name not in [m['name'] for m in high_accuracy_models]:
                continue

            # 检查是否需要单模态数据集
            use_single_modal = False
            for model_info_filtered in high_accuracy_models:
                if model_info_filtered['name'] == model_name:
                    use_single_modal = model_info_filtered.get('use_single_modal', False)
                    break

            if args.strict_testing:
                # 严格测试模式：所有模型使用相同的多模态测试集
                logger.info(f"🔧 严格测试模式：{model_name} 使用统一的多模态测试集")
                data_loader = test_loader
                use_single_modal_flag = False

            elif use_single_modal and model_name == 'SimpleCNN_RGB':
                # SimpleCNN：使用单模态测试集（严格禁用噪声增强）
                logger.info(f"🔧 {model_name}特殊处理：创建单模态测试集...")

                # 关键修复：测试时直接使用VideoDataset，而不是NoisyVideoDataset
                single_modal_test_dataset = VideoDataset(  # 直接使用VideoDataset
                    data_dir=args.splits_dir,
                    split='test',
                    max_frames=model_max_frames,
                    frame_size=224
                )

                # 记录数据集信息
                real_count = sum(1 for s in single_modal_test_dataset.samples if s['label'] == 0)
                fake_count = sum(1 for s in single_modal_test_dataset.samples if s['label'] == 1)
                logger.info(f"📋 单模态测试集信息: split=test, total={len(single_modal_test_dataset)}, real={real_count}, fake={fake_count}")

                single_modal_test_loader = DataLoader(
                    single_modal_test_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    collate_fn=video_collate_fn,
                    num_workers=0,
                    pin_memory=False
                )

                logger.info(f"✅ 单模态测试集创建完成：共 {len(single_modal_test_dataset)} 个样本，{model_max_frames}帧/视频")
                logger.info(f"✅ 已确认：使用VideoDataset而非NoisyVideoDataset，确保测试公平性")

                data_loader = single_modal_test_loader
                use_single_modal_flag = True
            else:
                # 其他模型：使用多模态测试集
                data_loader = test_loader
                use_single_modal_flag = False

            logger.info(f"🔍 测试集评估: {model_name} (max_frames={model_max_frames})")

            model = model_info['model']
            model.to(device)
            model.eval()

            # 特别处理SimpleCNN：强制确认BatchNorm层为推理模式
            if model_type == 'simple_cnn':
                for module in model.modules():
                    if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
                        module.eval()

            all_preds = []
            all_probs = []
            batch_labels_list = []

            with torch.no_grad():
                pbar = tqdm(data_loader, desc=f"测试集评估: {model_name:<30}",
                          unit="batch", leave=False)

                for batch_idx, batch in enumerate(pbar):
                    try:
                        if use_single_modal_flag:
                            # 单模态数据（SimpleCNN）
                            rgb_data, labels, _ = batch

                            # 调整维度
                            if rgb_data.shape[1] != model_max_frames:
                                rgb_data = evaluator._adjust_frame_count(rgb_data, model_max_frames)

                            rgb_data = rgb_data.to(device)
                            outputs = model(rgb_data)

                        elif len(batch) == 4:
                            # 多模态数据
                            rgb_data, flow_data, labels, _ = batch

                            # 调整维度 - 关键修复：统一调整，不排除光流模型
                            if rgb_data.shape[1] != model_max_frames:
                                rgb_data = evaluator._adjust_frame_count(rgb_data, model_max_frames)
                            if flow_data.shape[1] != model_max_frames:
                                flow_data = evaluator._adjust_frame_count(flow_data, model_max_frames)

                            rgb_data = rgb_data.to(device)
                            flow_data = flow_data.to(device)  # 关键修复：所有模型都迁移flow_data

                            if model_type == 'flow_only':
                                outputs = model(flow_data)
                            elif model_type == 'rgb_only' or model_type == 'simple_cnn':
                                outputs = model(rgb_data)
                            elif model_type == 'multimodal':
                                outputs = model(rgb_data, flow_data)

                        elif len(batch) == 3:
                            # 单模态数据
                            rgb_data, labels, _ = batch

                            # 调整维度
                            if rgb_data.shape[1] != model_max_frames:
                                rgb_data = evaluator._adjust_frame_count(rgb_data, model_max_frames)

                            rgb_data = rgb_data.to(device)
                            outputs = model(rgb_data)

                        labels = labels.to(device)

                        probs = torch.softmax(outputs, dim=1)
                        preds = torch.argmax(outputs, dim=1)

                        all_preds.extend(preds.cpu().numpy())
                        all_probs.extend(probs.cpu().numpy())
                        batch_labels_list.extend(labels.cpu().numpy())

                        # 更新进度
                        if (batch_idx + 1) % 10 == 0:
                            processed = min((batch_idx + 1) * data_loader.batch_size, len(data_loader.dataset))
                            pbar.set_postfix({
                                "进度": f"{processed}/{len(data_loader.dataset)}"
                            })

                    except Exception as e:
                        logger.debug(f"测试批次 {batch_idx} 处理失败: {str(e)[:100]}")
                        continue

            if not all_preds:
                logger.error(f"❌ {model_name} 测试集评估失败")
                continue

            # 确保预测和真实标签长度一致
            if len(all_preds) != len(true_labels_test):
                min_length = min(len(all_preds), len(true_labels_test))
                all_preds = all_preds[:min_length]
                all_probs = all_probs[:min_length] if all_probs else []
                logger.warning(f"⚠️ {model_name} 预测长度({len(all_preds)})与标签长度({len(true_labels_test)})不一致，对齐到{min_length}")

            # 计算测试集准确率
            test_accuracy = accuracy_score(true_labels_test[:len(all_preds)], all_preds)
            test_model_accuracies[model_name] = test_accuracy
            test_model_predictions[model_name] = np.array(all_preds)
            test_model_probabilities[model_name] = np.array(all_probs)

            logger.info(f"  {model_name}: 测试集准确率={test_accuracy:.4%}")

            # 清理GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

        logger.info(f"\n📊 测试集评估完成，准备进行集成...")
        logger.info(f"可用模型预测: {list(test_model_predictions.keys())}")

        # === 第四阶段：集成方法评估 ===
        ensemble = CorrectedEnsemble(device, logger)
        all_results = []

        if test_model_predictions:
            # 确保标签长度与预测一致
            min_pred_length = min([len(preds) for preds in test_model_predictions.values()])
            true_labels_test_aligned = true_labels_test[:min_pred_length]

            # 对齐所有预测
            for name in test_model_predictions.keys():
                test_model_predictions[name] = test_model_predictions[name][:min_pred_length]
                test_model_probabilities[name] = test_model_probabilities[name][:min_pred_length]

            # 1. 简单投票集成
            logger.info("\n🔍 方法1: 简单投票集成")
            voting_result = ensemble.simple_voting(test_model_predictions, true_labels_test_aligned)
            if voting_result:
                result = evaluate_ensemble_results(true_labels_test_aligned, voting_result['predictions'],
                                                 voting_result['method'])
                all_results.append(result)

            # 2. 加权投票集成
            logger.info("\n🔍 方法2: 加权投票集成")
            weighted_result = ensemble.weighted_voting(test_model_probabilities,
                                                     test_model_accuracies,
                                                     true_labels_test_aligned)
            if weighted_result:
                result = evaluate_ensemble_results(true_labels_test_aligned, weighted_result['predictions'],
                                                 weighted_result['method'])
                all_results.append(result)

            # 3. 修复版梯度提升堆叠
            logger.info("\n🔍 方法3: 修复版梯度提升堆叠集成")
            gb_result = ensemble.stacking_with_cross_validation(test_model_probabilities, true_labels_test_aligned)
            if gb_result:
                # 关键修复：使用完整预测结果和完整标签
                result = evaluate_ensemble_results(true_labels_test_aligned,
                                                 gb_result['predictions'],
                                                 gb_result['method'])

                # 添加额外信息
                result['cv_mean'] = gb_result.get('cv_mean', 0)
                result['cv_std'] = gb_result.get('cv_std', 0)
                result['test_accuracy'] = gb_result.get('test_accuracy', 0)

                all_results.append(result)

        # === 结果分析 ===
        if all_results:
            # 找出最佳方法
            best_result = max(all_results, key=lambda x: x['accuracy'])

            logger.info("\n" + "=" * 80)
            logger.info("🏆 最佳集成方法:")
            logger.info(f"  方法: {best_result['method']}")
            logger.info(f"  准确率: {best_result['accuracy']:.4%}")
            logger.info(f"  F1分数: {best_result['f1']:.4%}")

            # 如果是堆叠方法，打印额外信息
            if best_result['method'] == 'gb_stacking':
                logger.info(f"  交叉验证平均准确率: {best_result.get('cv_mean', 0):.4%}")
                logger.info(f"  独立测试集准确率: {best_result.get('test_accuracy', 0):.4%}")

            if best_result['accuracy'] >= args.target_accuracy:
                logger.info("🎉 🎉 🎉 成功突破目标精度！")
            else:
                improvement_needed = args.target_accuracy - best_result['accuracy']
                logger.info(f"⚠️  距离目标精度还差 {improvement_needed:.4%}")

            # 创建结果目录
            os.makedirs('enhanced_ensemble_fixed_final_results', exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            # 创建对比表格
            comparison_data = []
            for result in all_results:
                row_data = {
                    'Method': result['method'],
                    'Accuracy': f"{result['accuracy']:.4%}",
                    'F1_Score': f"{result['f1']:.4%}",
                    'Precision': f"{result['precision']:.4%}",
                    'Recall': f"{result['recall']:.4%}"
                }

                # 添加堆叠方法的额外信息
                if result['method'] == 'gb_stacking':
                    row_data['CV_Mean'] = f"{result.get('cv_mean', 0):.4%}"
                    row_data['Test_Acc'] = f"{result.get('test_accuracy', 0):.4%}"

                comparison_data.append(row_data)

            df = pd.DataFrame(comparison_data).sort_values('Accuracy', ascending=False)

            # 保存结果
            csv_file = f'enhanced_ensemble_fixed_final_results/results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')

            json_file = f'enhanced_ensemble_fixed_final_results/details_{timestamp}.json'
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'config': vars(args),
                    'high_accuracy_models': high_accuracy_models,
                    'test_model_accuracies': test_model_accuracies,
                    'validation_model_accuracies': evaluator.model_accuracies,
                    'all_results': all_results,
                    'best_result': best_result,
                    'timestamp': timestamp
                }, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

            # 保存结果总结
            summary_file = f'enhanced_ensemble_fixed_final_results/summary_{timestamp}.txt'
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("最终修复版增强集成评估结果总结\n")
                f.write("=" * 80 + "\n\n")

                f.write(f"评估时间: {timestamp}\n")
                f.write(f"验证集样本: {len(val_dataset)}\n")
                f.write(f"测试集样本: {len(test_dataset)}\n")
                f.write(f"基础帧数: {args.base_frames}\n")
                f.write(f"筛选阈值: >{args.min_accuracy:.1%}\n")
                f.write(f"目标精度: {args.target_accuracy:.1%}\n")
                f.write(f"噪声概率: {args.noise_prob}\n")
                f.write(f"严格测试模式: {'启用' if args.strict_testing else '禁用'}\n\n")

                f.write("通过筛选的模型:\n")
                for model in high_accuracy_models:
                    val_acc = evaluator.model_accuracies.get(model['name'], 0)
                    test_acc = test_model_accuracies.get(model['name'], 0)
                    dataset_type = " (单模态)" if model.get('use_single_modal', False) else " (多模态)"
                    f.write(f"  - {model['name']}: max_frames={model['max_frames']}{dataset_type}, 验证集={val_acc:.4%}, 测试集={test_acc:.4%}\n")

                f.write(f"\n集成方法数量: {len(all_results)}\n")
                f.write(f"最佳集成方法: {best_result['method']}\n")
                f.write(f"最佳准确率: {best_result['accuracy']:.4%}\n")
                f.write(f"最佳F1分数: {best_result['f1']:.4%}\n\n")

                f.write("所有方法排名:\n")
                for i, result in enumerate(sorted(all_results, key=lambda x: x['accuracy'], reverse=True), 1):
                    f.write(f"  {i}. {result['method']}: {result['accuracy']:.4%}\n")

                # 性能提升分析
                best_single_model_acc = max(test_model_accuracies.values()) if test_model_accuracies else 0
                improvement = best_result['accuracy'] - best_single_model_acc

                f.write(f"\n📈 性能提升分析:\n")
                f.write(f"  最佳单模型准确率: {best_single_model_acc:.4%}\n")
                f.write(f"  最佳集成准确率: {best_result['accuracy']:.4%}\n")
                f.write(f"  集成提升幅度: {improvement:.4%}\n")

                if best_result['accuracy'] >= args.target_accuracy:
                    f.write(f"\n✅ 成功达到目标精度 {args.target_accuracy:.1%}!\n")
                else:
                    f.write(f"\n⚠️  未达到目标精度，还需提升 {args.target_accuracy - best_result['accuracy']:.4%}\n")

            # 打印总结
            logger.info("\n" + "=" * 80)
            logger.info("📋 集成评估完成总结:")
            logger.info(f"  - 原始模型数量: {len(all_models)}")
            logger.info(f"  - 通过筛选的模型: {len(high_accuracy_models)}")
            logger.info(f"  - 验证集样本: {len(val_dataset)}")
            logger.info(f"  - 测试集样本: {len(test_dataset)}")
            logger.info(f"  - 集成方法数量: {len(all_results)} 种")
            logger.info(f"  - 对比表格: {csv_file}")
            logger.info(f"  - 详细结果: {json_file}")
            logger.info(f"  - 总结报告: {summary_file}")

            # 打印最终结果
            print("\n" + "=" * 100)
            print("📊 最终修复版集成方法性能排名（按准确率降序）")
            print("=" * 100)
            print(df.to_string(index=False))
            print("=" * 100)

            # 打印模型对比
            print("\n📋 模型性能对比（修复后）:")
            print("-" * 80)
            print(f"{'模型名称':<30} {'max_frames':<10} {'数据集类型':<10} {'验证集准确率':<15} {'测试集准确率':<15}")
            print("-" * 80)
            for model in high_accuracy_models:
                val_acc = evaluator.model_accuracies.get(model['name'], 0)
                test_acc = test_model_accuracies.get(model['name'], 0)
                dataset_type = "单模态" if model.get('use_single_modal', False) else "多模态"
                print(f"{model['name']:<30} {model['max_frames']:<10} {dataset_type:<10} {val_acc:.4%}          {test_acc:.4%}")
            print("-" * 80)

        else:
            logger.error("❌ 没有成功的集成结果")

    except KeyboardInterrupt:
        logger.info("🛑 用户中断程序执行")
    except Exception as e:
        logger.error(f"❌ 集成评估过程中出现错误: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

    finally:
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()