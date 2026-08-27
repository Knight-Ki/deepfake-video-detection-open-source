import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Union
import logging


class ModelEnsemble:
    """模型集成器 - 结合多个模型的预测"""

    def __init__(self, models: List[nn.Module], model_names: List[str] = None):
        """
        Args:
            models: 模型列表
            model_names: 模型名称列表
        """
        self.models = models
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
        self.logger = logging.getLogger(__name__)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 将模型移动到设备
        for model in self.models:
            model.to(self.device)
            model.eval()

        self.logger.info(f"初始化集成器，包含 {len(self.models)} 个模型")
        for name in self.model_names:
            self.logger.info(f"  - {name}")

    def predict_proba(self, rgb_data: torch.Tensor, flow_data: torch.Tensor = None) -> torch.Tensor:
        """
        获取所有模型的概率预测

        Args:
            rgb_data: RGB数据 [B, T, 3, H, W]
            flow_data: 光流数据 [B, T, 2, H, W] (可选)

        Returns:
            平均概率 [B, 2]
        """
        all_probs = []

        with torch.no_grad():
            for i, model in enumerate(self.models):
                try:
                    # 根据模型类型选择输入
                    if hasattr(model, 'backbone_name'):
                        if 'flow' in self.model_names[i].lower():
                            # 光流模型
                            if flow_data is not None:
                                probs = torch.softmax(model(flow_data), dim=1)
                            else:
                                self.logger.warning(f"光流模型 {self.model_names[i]} 需要光流输入")
                                continue
                        else:
                            # RGB模型
                            probs = torch.softmax(model(rgb_data), dim=1)
                    else:
                        # 多模态模型
                        if flow_data is not None:
                            probs = torch.softmax(model(rgb_data, flow_data), dim=1)
                        else:
                            probs = torch.softmax(model(rgb_data), dim=1)

                    all_probs.append(probs)
                    self.logger.debug(f"模型 {self.model_names[i]} 预测完成")

                except Exception as e:
                    self.logger.error(f"模型 {self.model_names[i]} 预测失败: {e}")
                    continue

        if not all_probs:
            raise ValueError("所有模型预测都失败了")

        # 平均所有模型的概率
        avg_probs = torch.stack(all_probs).mean(dim=0)
        return avg_probs

    def predict(self, rgb_data: torch.Tensor, flow_data: torch.Tensor = None, threshold: float = 0.5) -> torch.Tensor:
        """
        获取集成预测结果

        Args:
            rgb_data: RGB数据
            flow_data: 光流数据
            threshold: 分类阈值

        Returns:
            预测标签 [B]
        """
        probs = self.predict_proba(rgb_data, flow_data)
        # 取伪造类的概率
        fake_probs = probs[:, 1]
        predictions = (fake_probs > threshold).long()
        return predictions

    def predict_with_confidence(self, rgb_data: torch.Tensor, flow_data: torch.Tensor = None) -> tuple:
        """
        返回预测结果和置信度

        Returns:
            (predictions, confidence_scores)
        """
        probs = self.predict_proba(rgb_data, flow_data)
        confidence, predictions = torch.max(probs, dim=1)
        return predictions, confidence


class WeightedEnsemble(ModelEnsemble):
    """加权模型集成"""

    def __init__(self, models: List[nn.Module], weights: List[float], model_names: List[str] = None):
        """
        Args:
            models: 模型列表
            weights: 权重列表，总和应为1
            model_names: 模型名称列表
        """
        super().__init__(models, model_names)

        if len(weights) != len(models):
            raise ValueError("权重数量必须与模型数量相同")

        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("权重总和必须为1")

        self.weights = torch.tensor(weights).to(self.device)
        self.logger.info(f"初始化加权集成，权重: {weights}")

    def predict_proba(self, rgb_data: torch.Tensor, flow_data: torch.Tensor = None) -> torch.Tensor:
        """加权概率预测"""
        all_probs = []
        valid_models = []
        valid_weights = []

        with torch.no_grad():
            for i, model in enumerate(self.models):
                try:
                    if hasattr(model, 'backbone_name'):
                        if 'flow' in self.model_names[i].lower():
                            if flow_data is not None:
                                probs = torch.softmax(model(flow_data), dim=1)
                            else:
                                continue
                        else:
                            probs = torch.softmax(model(rgb_data), dim=1)
                    else:
                        if flow_data is not None:
                            probs = torch.softmax(model(rgb_data, flow_data), dim=1)
                        else:
                            probs = torch.softmax(model(rgb_data), dim=1)

                    all_probs.append(probs)
                    valid_models.append(i)
                    valid_weights.append(self.weights[i])

                except Exception as e:
                    self.logger.warning(f"模型 {self.model_names[i]} 跳过: {e}")
                    continue

        if not all_probs:
            raise ValueError("所有模型预测都失败了")

        # 重新归一化权重
        valid_weights = torch.tensor(valid_weights).to(self.device)
        valid_weights = valid_weights / valid_weights.sum()

        # 加权平均
        weighted_probs = torch.zeros_like(all_probs[0])
        for i, idx in enumerate(valid_models):
            weighted_probs += all_probs[i] * valid_weights[i]

        return weighted_probs


class MajorityVotingEnsemble:
    """多数投票集成"""

    def __init__(self, models: List[nn.Module], model_names: List[str] = None):
        self.models = models
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)

        for model in self.models:
            model.to(self.device)
            model.eval()

    def predict(self, rgb_data: torch.Tensor, flow_data: torch.Tensor = None) -> torch.Tensor:
        """多数投票预测"""
        all_predictions = []

        with torch.no_grad():
            for i, model in enumerate(self.models):
                try:
                    if hasattr(model, 'backbone_name'):
                        if 'flow' in self.model_names[i].lower():
                            if flow_data is not None:
                                outputs = model(flow_data)
                            else:
                                continue
                        else:
                            outputs = model(rgb_data)
                    else:
                        if flow_data is not None:
                            outputs = model(rgb_data, flow_data)
                        else:
                            outputs = model(rgb_data)

                    preds = torch.argmax(outputs, dim=1)
                    all_predictions.append(preds)

                except Exception as e:
                    self.logger.warning(f"模型 {self.model_names[i]} 投票跳过: {e}")
                    continue

        if not all_predictions:
            raise ValueError("所有模型投票都失败了")

        # 堆叠所有预测 [num_models, batch_size]
        all_preds = torch.stack(all_predictions)

        # 多数投票
        majority_votes, _ = torch.mode(all_preds, dim=0)
        return majority_votes


def load_ensemble_models(model_configs: List[Dict]) -> ModelEnsemble:
    """
    加载集成模型

    Args:
        model_configs: 模型配置列表
            [
                {
                    'type': 'rgb'/'flow'/'multimodal',
                    'path': '模型路径',
                    'model_class': 模型类,
                    'name': '模型名称',
                    'weight': 权重(可选)
                }
            ]

    Returns:
        集成器实例
    """
    models = []
    model_names = []
    weights = []

    for config in model_configs:
        try:
            # 加载模型
            model = config['model_class'](num_classes=2, pretrained=False)
            state_dict = torch.load(config['path'], map_location='cpu')
            model.load_state_dict(state_dict)
            models.append(model)
            model_names.append(config['name'])

            # 记录权重
            if 'weight' in config:
                weights.append(config['weight'])
            else:
                weights.append(1.0)

            print(f"✅ 加载模型: {config['name']}")

        except Exception as e:
            print(f"❌ 加载模型失败 {config['name']}: {e}")
            continue

    # 如果指定了权重，使用加权集成
    if any(w != 1.0 for w in weights) and len(weights) == len(models):
        # 归一化权重
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        return WeightedEnsemble(models, normalized_weights, model_names)
    else:
        return ModelEnsemble(models, model_names)