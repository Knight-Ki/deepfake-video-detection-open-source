# intelligent_ensemble.py
import torch
import torch.nn as nn
import numpy as np
import logging
from sklearn.metrics import accuracy_score, f1_score
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier


class IntelligentEnsemble:
    """智能集成学习 - 动态权重和Stacking"""

    def __init__(self, device, base_models, base_model_names):
        self.device = device
        self.base_models = base_models  # 基础模型列表
        self.base_model_names = base_model_names  # 模型名称列表
        self.logger = logging.getLogger(__name__)
        self.meta_model = None  # Stacking的第二层模型

        self.logger.info(f"初始化智能集成学习器，包含 {len(base_models)} 个基础模型")

    def evaluate_individual_models(self, data_loader):
        """评估每个基础模型的性能"""
        model_performance = {}

        for model, name in zip(self.base_models, self.base_model_names):
            self.logger.info(f"评估基础模型: {name}")

            all_preds = []
            all_labels = []
            all_probs = []

            model.eval()
            with torch.no_grad():
                for rgb_batch, flow_batch, labels, _ in data_loader:
                    rgb_batch = rgb_batch.to(self.device)
                    flow_batch = flow_batch.to(self.device)
                    labels = labels.to(self.device)

                    # 根据模型类型处理输入
                    if 'Flow' in name:
                        outputs = model(flow_batch)
                    elif 'RGB' in name:
                        outputs = model(rgb_batch)
                    elif 'Multimodal' in name or 'Transformer' in name:
                        outputs = model(rgb_batch, flow_batch)
                    else:
                        outputs = model(rgb_batch)

                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)

                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())

            # 计算指标
            accuracy = accuracy_score(all_labels, all_preds)
            f1 = f1_score(all_labels, all_preds, average='weighted')

            model_performance[name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'predictions': all_preds,
                'probabilities': all_probs
            }

            self.logger.info(f"  {name}: 准确率={accuracy:.4f}, F1={f1:.4f}")

        return model_performance

    def dynamic_weighted_voting(self, test_loader, val_performance=None):
        """动态加权投票"""
        self.logger.info("🔧 执行动态加权投票")

        if val_performance is None:
            self.logger.warning("未提供验证集性能，使用等权重")
            weights = {name: 1.0 for name in self.base_model_names}
        else:
            # 基于验证集性能计算权重
            weights = {}
            for name, perf in val_performance.items():
                # 综合评分：70%准确率 + 30%F1
                composite_score = 0.7 * perf['accuracy'] + 0.3 * perf['f1_score']
                weights[name] = composite_score

        # 归一化权重
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}

        self.logger.info("模型权重:")
        for name, weight in weights.items():
            self.logger.info(f"  {name}: {weight:.4f}")

        # 加权投票
        all_predictions = []
        all_labels = []
        all_weighted_probs = []

        with torch.no_grad():
            for rgb_batch, flow_batch, labels, _ in test_loader:
                rgb_batch = rgb_batch.to(self.device)
                flow_batch = flow_batch.to(self.device)
                labels = labels.to(self.device)

                batch_weighted_probs = torch.zeros((rgb_batch.shape[0], 2), device=self.device)

                # 每个模型的加权贡献
                for model, name in zip(self.base_models, self.base_model_names):
                    weight = weights[name]

                    if 'Flow' in name:
                        outputs = model(flow_batch)
                    elif 'RGB' in name:
                        outputs = model(rgb_batch)
                    elif 'Multimodal' in name or 'Transformer' in name:
                        outputs = model(rgb_batch, flow_batch)
                    else:
                        outputs = model(rgb_batch)

                    probs = torch.softmax(outputs, dim=1)
                    batch_weighted_probs += weight * probs

                # 最终预测
                ensemble_predictions = torch.argmax(batch_weighted_probs, dim=1)
                all_predictions.extend(ensemble_predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_weighted_probs.extend(batch_weighted_probs.cpu().numpy())

        return all_predictions, all_labels, all_weighted_probs

    def train_stacking_model(self, train_loader, val_loader=None):
        """训练Stacking的第二层模型"""
        self.logger.info("🔧 训练Stacking集成模型")

        # 收集第一层模型的特征
        X_train_features = []
        y_train = []

        # 在训练集上收集特征
        for rgb_batch, flow_batch, labels, _ in train_loader:
            rgb_batch = rgb_batch.to(self.device)
            flow_batch = flow_batch.to(self.device)

            batch_features = []

            # 每个基础模型的预测概率作为特征
            for model, name in zip(self.base_models, self.base_model_names):
                model.eval()
                with torch.no_grad():
                    if 'Flow' in name:
                        outputs = model(flow_batch)
                    elif 'RGB' in name:
                        outputs = model(rgb_batch)
                    elif 'Multimodal' in name or 'Transformer' in name:
                        outputs = model(rgb_batch, flow_batch)
                    else:
                        outputs = model(rgb_batch)

                    probs = torch.softmax(outputs, dim=1)
                    batch_features.append(probs.cpu().numpy())

            # 拼接所有模型的预测
            batch_features = np.concatenate(batch_features, axis=1)
            X_train_features.append(batch_features)
            y_train.append(labels.numpy())

        X_train = np.concatenate(X_train_features, axis=0)
        y_train = np.concatenate(y_train, axis=0)

        # 如果有验证集，收集验证特征
        if val_loader:
            X_val_features = []
            y_val = []

            for rgb_batch, flow_batch, labels, _ in val_loader:
                rgb_batch = rgb_batch.to(self.device)
                flow_batch = flow_batch.to(self.device)

                batch_features = []

                for model, name in zip(self.base_models, self.base_model_names):
                    model.eval()
                    with torch.no_grad():
                        if 'Flow' in name:
                            outputs = model(flow_batch)
                        elif 'RGB' in name:
                            outputs = model(rgb_batch)
                        elif 'Multimodal' in name or 'Transformer' in name:
                            outputs = model(rgb_batch, flow_batch)
                        else:
                            outputs = model(rgb_batch)

                        probs = torch.softmax(outputs, dim=1)
                        batch_features.append(probs.cpu().numpy())

                batch_features = np.concatenate(batch_features, axis=1)
                X_val_features.append(batch_features)
                y_val.append(labels.numpy())

            X_val = np.concatenate(X_val_features, axis=0)
            y_val = np.concatenate(y_val, axis=0)
        else:
            X_val, y_val = None, None

        # 训练第二层模型（LightGBM）
        self.logger.info(f"训练Stacking模型，训练集形状: {X_train.shape}")

        # 使用LightGBM
        lgb_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'seed': 42,
            'n_jobs': -1
        }

        # 准备数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        if X_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            self.meta_model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=100,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(10)]
            )
        else:
            self.meta_model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=100,
                callbacks=[lgb.log_evaluation(10)]
            )

        self.logger.info("✅ Stacking模型训练完成")
        return self.meta_model

    def stacking_predict(self, test_loader):
        """使用Stacking模型进行预测"""
        if self.meta_model is None:
            raise ValueError("Stacking模型未训练，请先调用train_stacking_model")

        self.logger.info("🔧 使用Stacking模型进行预测")

        X_test_features = []
        y_test = []

        # 收集测试集特征
        for rgb_batch, flow_batch, labels, _ in test_loader:
            rgb_batch = rgb_batch.to(self.device)
            flow_batch = flow_batch.to(self.device)

            batch_features = []

            for model, name in zip(self.base_models, self.base_model_names):
                model.eval()
                with torch.no_grad():
                    if 'Flow' in name:
                        outputs = model(flow_batch)
                    elif 'RGB' in name:
                        outputs = model(rgb_batch)
                    elif 'Multimodal' in name or 'Transformer' in name:
                        outputs = model(rgb_batch, flow_batch)
                    else:
                        outputs = model(rgb_batch)

                    probs = torch.softmax(outputs, dim=1)
                    batch_features.append(probs.cpu().numpy())

            batch_features = np.concatenate(batch_features, axis=1)
            X_test_features.append(batch_features)
            y_test.append(labels.numpy())

        X_test = np.concatenate(X_test_features, axis=0)
        y_test = np.concatenate(y_test, axis=0)

        # 使用Stacking模型预测
        stacking_probs = self.meta_model.predict(X_test, num_iteration=self.meta_model.best_iteration)
        stacking_predictions = (stacking_probs > 0.5).astype(int)

        return stacking_predictions, y_test, stacking_probs

    def hybrid_ensemble(self, test_loader, val_performance=None):
        """混合集成：加权投票 + Stacking"""
        self.logger.info("🔧 执行混合集成策略")

        # 1. 动态加权投票结果
        dv_predictions, dv_labels, dv_probs = self.dynamic_weighted_voting(test_loader, val_performance)

        # 2. Stacking结果（如果已训练）
        if self.meta_model is not None:
            st_predictions, st_labels, st_probs = self.stacking_predict(test_loader)

            # 3. 结合两种集成方法（简单平均）
            final_predictions = []
            final_probs = []

            for dv_pred, dv_prob, st_pred, st_prob in zip(dv_predictions, dv_probs, st_predictions, st_probs):
                # 平均概率
                avg_prob = (dv_prob[1] + st_prob) / 2
                final_prob = [1 - avg_prob, avg_prob]
                final_pred = 1 if avg_prob > 0.5 else 0

                final_predictions.append(final_pred)
                final_probs.append(final_prob)

            return final_predictions, dv_labels, final_probs
        else:
            return dv_predictions, dv_labels, dv_probs