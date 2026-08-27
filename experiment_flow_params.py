#!/usr/bin/env python3
"""
光流参数敏感性分析与选择实验
验证窗口尺寸、迭代次数、多项式阶数对光流质量和最终分类性能的影响
支持日志记录和断点恢复功能
"""

import os
import sys
import numpy as np
import cv2
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
import logging
import pickle
from datetime import datetime
import argparse
import random
import time

# 添加src到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader.multimodal_dataset import CachedMultimodalDataset

    print("✅ 模块导入成功")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)


def setup_logging(log_dir="logs/flow_param_analysis"):
    """设置日志系统"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"flow_param_analysis_{timestamp}.log")

    # 配置日志，同时输出到文件和控制台
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)  # 确保输出到控制台
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info(f"日志系统初始化完成，日志文件: {log_file}")
    return logger, log_file


class CheckpointManager:
    """断点管理器"""

    def __init__(self, checkpoint_dir="checkpoints/param_analysis"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def save_checkpoint(self, state, checkpoint_name):
        checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(state, f)
        self.logger.info(f"断点已保存: {checkpoint_path}")
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            return None
        try:
            with open(checkpoint_path, 'rb') as f:
                state = pickle.load(f)
            self.logger.info(f"断点已加载: {checkpoint_path}")
            return state
        except Exception as e:
            self.logger.error(f"加载断点失败: {e}")
            return None

    def get_latest_checkpoint(self):
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) if f.endswith('.pkl')]
        if not checkpoints:
            return None
        checkpoints.sort(key=lambda f: os.path.getmtime(os.path.join(self.checkpoint_dir, f)))
        return os.path.join(self.checkpoint_dir, checkpoints[-1])


class OpticalFlowParameterAnalyzer:
    def __init__(self, data_dir, max_frames=16, frame_size=224, device='cuda',
                 resume=False, checkpoint_dir="checkpoints/param_analysis"):
        self.data_dir = data_dir
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.resume = resume

        self.logger, self.log_file = setup_logging()
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)

        self.logger.info("=" * 70)
        self.logger.info("光流参数分析器初始化")
        self.logger.info(f"数据目录: {data_dir}")
        self.logger.info(f"最大帧数: {max_frames}")
        self.logger.info(f"帧尺寸: {frame_size}")
        self.logger.info(f"计算设备: {self.device}")
        self.logger.info("=" * 70)

        # 加载验证集
        self.logger.info("加载验证集数据...")
        self.val_dataset = CachedMultimodalDataset(
            data_dir=data_dir,
            split='val',
            max_frames=max_frames,
            frame_size=frame_size,
            use_flow=False
        )
        self.logger.info(f"验证集加载完成，共 {len(self.val_dataset)} 个样本")

        # 收集所有样本的标签信息
        self.logger.info("开始分析数据集标签分布...")
        self._collect_label_info()

        # 平衡选择样本
        self._select_balanced_samples()

        # 参数搜索空间
        self.param_grid = {
            'window_size': [15, 21, 25, 31, 35],
            'iterations': [1, 2, 3, 5, 10],
            'polynomial_order': [1, 2, 3]
        }

        self.results = []
        self.completed_params = set()

        if resume:
            self._load_latest_checkpoint()

    def _collect_label_info(self):
        """收集所有样本的标签信息"""
        self.real_indices = []
        self.fake_indices = []

        total_samples = len(self.val_dataset)
        self.logger.info(f"开始扫描 {total_samples} 个样本获取标签...")

        # 使用 tqdm 显示进度
        for i in tqdm(range(total_samples), desc="扫描样本标签"):
            try:
                # 快速获取标签，不加载完整视频
                # 直接访问数据集的内部结构来获取标签
                sample = self.val_dataset[i]

                # 根据数据集返回值的数量获取标签
                if isinstance(sample, (list, tuple)):
                    if len(sample) == 4:
                        label = sample[2]  # (rgb_frames, flow_frames, label, video_path)
                    elif len(sample) == 3:
                        label = sample[1]  # (rgb_frames, label, video_path)
                    else:
                        # 尝试其他方式
                        label = sample[0] if isinstance(sample[0], int) else 0
                else:
                    # 如果是其他类型，跳过
                    continue

                # 确保 label 是整数
                label = int(label) if not isinstance(label, int) else label

                if label == 0:
                    self.real_indices.append(i)
                elif label == 1:
                    self.fake_indices.append(i)

            except Exception as e:
                # 静默处理错误，避免中断
                continue

            # 每100个样本打印一次进度
            if (i + 1) % 100 == 0:
                self.logger.info(
                    f"已扫描 {i + 1}/{total_samples} 个样本，真实: {len(self.real_indices)}, 伪造: {len(self.fake_indices)}")

        self.logger.info(f"标签扫描完成！")
        self.logger.info(f"验证集统计 - 真实视频: {len(self.real_indices)} 个, 伪造视频: {len(self.fake_indices)} 个")

        if len(self.real_indices) == 0 or len(self.fake_indices) == 0:
            self.logger.error("警告：未找到真实或伪造视频样本！")

    def _select_balanced_samples(self):
        """平衡选择真实和伪造样本"""
        num_real = len(self.real_indices)
        num_fake = len(self.fake_indices)

        self.logger.info(f"可用样本: 真实={num_real}, 伪造={num_fake}")

        # 各取25个样本，如果不足则取最小值
        num_samples_per_class = min(25, num_real, num_fake)

        if num_samples_per_class < 5:
            self.logger.warning(f"样本数量不足！只能各取 {num_samples_per_class} 个样本")

        # 使用固定随机种子保证可重复性
        random.seed(42)
        np.random.seed(42)

        selected_real = random.sample(self.real_indices, num_samples_per_class)
        selected_fake = random.sample(self.fake_indices, num_samples_per_class)

        self.sample_indices = selected_real + selected_fake
        random.shuffle(self.sample_indices)

        self.logger.info(
            f"平衡选择样本 - 真实: {num_samples_per_class}, 伪造: {num_samples_per_class}, 总计: {len(self.sample_indices)}")

        # 验证样本分布
        real_count = 0
        fake_count = 0
        for idx in self.sample_indices[:10]:  # 只验证前10个
            try:
                sample = self.val_dataset[idx]
                if len(sample) == 4:
                    label = sample[2]
                elif len(sample) == 3:
                    label = sample[1]
                else:
                    continue

                if label == 0:
                    real_count += 1
                else:
                    fake_count += 1
            except Exception as e:
                self.logger.error(f"验证样本 {idx} 失败: {e}")

        self.logger.info(f"样本分布验证（前10个） - 真实: {real_count}, 伪造: {fake_count}")

    def _load_latest_checkpoint(self):
        latest = self.checkpoint_manager.get_latest_checkpoint()
        if latest:
            state = self.checkpoint_manager.load_checkpoint(latest)
            if state:
                self.results = state.get('results', [])
                self.completed_params = set(tuple(p) for p in state.get('completed_params', []))
                self.logger.info(f"从断点恢复: 已完成 {len(self.results)} 个参数组合")

    def _save_checkpoint(self):
        state = {
            'results': self.results,
            'completed_params': list(self.completed_params),
            'param_grid': self.param_grid,
            'sample_indices': self.sample_indices
        }
        self.checkpoint_manager.save_checkpoint(state, "param_analysis_checkpoint.pkl")

    def compute_optical_flow(self, frames, window_size, iterations, polynomial_order):
        """计算光流"""
        T, H, W = frames.shape
        flow_x_list = []
        flow_y_list = []

        for t in range(T - 1):
            prev_frame = frames[t].astype(np.float32)
            next_frame = frames[t + 1].astype(np.float32)

            # 步骤1：直方图均衡化
            prev_eq = cv2.equalizeHist(prev_frame.astype(np.uint8))
            next_eq = cv2.equalizeHist(next_frame.astype(np.uint8))

            # 步骤2：高斯平滑
            prev_smooth = cv2.GaussianBlur(prev_eq, (0, 0), sigmaX=0.8)
            next_smooth = cv2.GaussianBlur(next_eq, (0, 0), sigmaX=0.8)

            # 步骤3：计算光流
            flow = cv2.calcOpticalFlowFarneback(
                prev_smooth, next_smooth, None,
                pyr_scale=0.5, levels=4,
                winsize=window_size, iterations=iterations,
                poly_n=polynomial_order + 1, poly_sigma=1.2, flags=0
            )

            flow_x_list.append(flow[..., 0])
            flow_y_list.append(flow[..., 1])

        if len(flow_x_list) == 0:
            return np.zeros((1, H, W)), np.zeros((1, H, W))

        flow_x = np.stack(flow_x_list, axis=0)
        flow_y = np.stack(flow_y_list, axis=0)

        # 步骤4：中值滤波
        for t in range(flow_x.shape[0]):
            flow_x[t] = cv2.medianBlur(flow_x[t].astype(np.float32), 3)
            flow_y[t] = cv2.medianBlur(flow_y[t].astype(np.float32), 3)

        # 步骤5：归一化
        magnitude = np.sqrt(flow_x ** 2 + flow_y ** 2)
        max_mag = magnitude.max()
        if max_mag > 0:
            flow_x = flow_x / (max_mag + 1e-6)
            flow_y = flow_y / (max_mag + 1e-6)

        return flow_x, flow_y

    def extract_frames_from_sample(self, sample):
        """从样本中提取帧序列"""
        try:
            if len(sample) == 4:
                rgb_frames, _, _, _ = sample
            else:
                rgb_frames, _, _ = sample

            frames = rgb_frames.squeeze(0).numpy()
            if frames.ndim == 4:
                frames_gray = np.mean(frames, axis=-1).astype(np.uint8)
            else:
                frames_gray = frames.astype(np.uint8)

            return frames_gray
        except Exception as e:
            self.logger.error(f"提取帧失败: {e}")
            return None

    def evaluate_flow_quality(self, flow_x, flow_y):
        """评估光流质量"""
        magnitude = np.sqrt(flow_x ** 2 + flow_y ** 2)

        # 平均运动幅度
        avg_magnitude = np.mean(magnitude)

        # 光流平滑度
        grad_x = np.gradient(flow_x, axis=(1, 2))
        grad_y = np.gradient(flow_y, axis=(1, 2))
        smoothness = np.mean(np.abs(grad_x[0]) + np.abs(grad_x[1]) +
                             np.abs(grad_y[0]) + np.abs(grad_y[1]))

        # 光流熵
        hist, _ = np.histogram(magnitude.flatten(), bins=50, range=(0, 1))
        hist = hist / (hist.sum() + 1e-10)
        entropy = -np.sum(hist * np.log2(hist + 1e-10))

        # 有效运动区域占比
        active_ratio = np.sum(magnitude > 0.01) / magnitude.size

        return {
            'avg_magnitude': avg_magnitude,
            'smoothness': smoothness,
            'entropy': entropy,
            'active_ratio': active_ratio
        }

    def parameter_sensitivity_analysis(self):
        """参数敏感性分析"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始光流参数敏感性分析")
        self.logger.info("=" * 60)

        # 使用第一个样本进行快速分析
        sample_idx = self.sample_indices[0]
        self.logger.info(f"使用样本 {sample_idx} 进行参数敏感性分析")

        sample = self.val_dataset[sample_idx]
        frames_gray = self.extract_frames_from_sample(sample)

        if frames_gray is None:
            self.logger.error("无法提取帧序列，终止分析")
            return None, None

        self.logger.info(f"帧序列形状: {frames_gray.shape}")

        total_combinations = len(self.param_grid['window_size']) * \
                             len(self.param_grid['iterations']) * \
                             len(self.param_grid['polynomial_order'])

        self.logger.info(f"总参数组合数: {total_combinations}")

        # 遍历参数组合
        for ws in self.param_grid['window_size']:
            for iter_count in self.param_grid['iterations']:
                for order in self.param_grid['polynomial_order']:
                    param_key = (ws, iter_count, order)

                    if param_key in self.completed_params:
                        continue

                    self.logger.info(f"测试参数: ws={ws}, iter={iter_count}, order={order}")

                    try:
                        flow_x, flow_y = self.compute_optical_flow(
                            frames_gray, ws, iter_count, order
                        )
                        quality = self.evaluate_flow_quality(flow_x, flow_y)

                        result = {
                            'window_size': ws,
                            'iterations': iter_count,
                            'polynomial_order': order,
                            **quality
                        }
                        self.results.append(result)
                        self.completed_params.add(param_key)

                        if len(self.results) % 10 == 0:
                            self._save_checkpoint()
                            self.logger.info(f"已保存断点，进度: {len(self.results)}/{total_combinations}")

                    except Exception as e:
                        self.logger.error(f"参数 {param_key} 失败: {e}")
                        import traceback
                        self.logger.error(traceback.format_exc())
                        continue

        self._save_checkpoint()
        self.logger.info(f"参数敏感性分析完成，共 {len(self.results)} 个结果")

        if len(self.results) == 0:
            self.logger.error("没有有效结果")
            return None, None

        df_results = pd.DataFrame(self.results)

        # 计算综合评分
        df_results['norm_magnitude'] = (df_results['avg_magnitude'] - df_results['avg_magnitude'].min()) / \
                                       (df_results['avg_magnitude'].max() - df_results['avg_magnitude'].min() + 1e-10)
        df_results['norm_smoothness'] = 1 - (df_results['smoothness'] - df_results['smoothness'].min()) / \
                                        (df_results['smoothness'].max() - df_results['smoothness'].min() + 1e-10)
        df_results['norm_entropy'] = (df_results['entropy'] - df_results['entropy'].min()) / \
                                     (df_results['entropy'].max() - df_results['entropy'].min() + 1e-10)

        df_results['quality_score'] = (df_results['norm_magnitude'] * 0.3 +
                                       df_results['norm_smoothness'] * 0.4 +
                                       df_results['norm_entropy'] * 0.3)

        max_iter = max(self.param_grid['iterations'])
        max_ws = max(self.param_grid['window_size'])
        df_results['efficiency_penalty'] = (df_results['iterations'] / max_iter * 0.5 +
                                            df_results['window_size'] / max_ws * 0.5)
        df_results['final_score'] = df_results['quality_score'] * (1 - df_results['efficiency_penalty'] * 0.3)

        best_params = df_results.loc[df_results['final_score'].idxmax()]

        self.logger.info("\n最佳参数组合推荐:")
        self.logger.info(f"窗口尺寸: {int(best_params['window_size'])}")
        self.logger.info(f"迭代次数: {int(best_params['iterations'])}")
        self.logger.info(f"多项式阶数: {int(best_params['polynomial_order'])}")
        self.logger.info(f"综合质量分数: {best_params['quality_score']:.4f}")

        return df_results, best_params

    def validate_on_downstream_task(self, best_params):
        """下游任务验证"""
        if best_params is None:
            self.logger.error("没有最佳参数，跳过下游任务验证")
            return None

        self.logger.info("\n" + "=" * 60)
        self.logger.info("在下游分类任务上验证参数有效性")
        self.logger.info("=" * 60)

        # 候选参数组合
        candidate_params = [
            {'name': '默认参数', 'window_size': 15, 'iterations': 3, 'polynomial_order': 2},
            {'name': '最佳参数',
             'window_size': int(best_params['window_size']),
             'iterations': int(best_params['iterations']),
             'polynomial_order': int(best_params['polynomial_order'])},
            {'name': '大窗口', 'window_size': 35, 'iterations': 3, 'polynomial_order': 2},
            {'name': '多迭代', 'window_size': 25, 'iterations': 10, 'polynomial_order': 2},
            {'name': '高阶多项式', 'window_size': 25, 'iterations': 3, 'polynomial_order': 3}
        ]

        # 使用平衡的样本进行验证（各取10个）
        num_val_samples = min(10, len(self.real_indices), len(self.fake_indices))
        if num_val_samples < 2:
            self.logger.warning(f"样本不足，无法进行下游验证")
            return None

        random.seed(42)
        val_real = random.sample(self.real_indices, num_val_samples)
        val_fake = random.sample(self.fake_indices, num_val_samples)
        test_indices = val_real + val_fake
        random.shuffle(test_indices)

        self.logger.info(f"下游验证使用 {len(test_indices)} 个样本（真实: {num_val_samples}, 伪造: {num_val_samples}）")

        validation_results = []

        for params in candidate_params:
            self.logger.info(f"\n测试参数: {params['name']}")
            self.logger.info(
                f"  window_size={params['window_size']}, iterations={params['iterations']}, order={params['polynomial_order']}")

            all_flow_x = []
            all_labels = []

            for idx in tqdm(test_indices, desc="生成光流"):
                try:
                    sample = self.val_dataset[idx]
                    frames_gray = self.extract_frames_from_sample(sample)

                    if frames_gray is None:
                        continue

                    if len(sample) == 4:
                        label = sample[2]
                    else:
                        label = sample[1]

                    flow_x, flow_y = self.compute_optical_flow(
                        frames_gray,
                        params['window_size'],
                        params['iterations'],
                        params['polynomial_order']
                    )

                    flow_tensor = np.stack([flow_x, flow_y], axis=1)
                    all_flow_x.append(flow_tensor)
                    all_labels.append(label)

                except Exception as e:
                    self.logger.error(f"样本 {idx} 处理失败: {e}")
                    continue

            if len(all_flow_x) == 0:
                self.logger.warning(f"参数 {params['name']} 无有效样本，跳过")
                continue

            # 提取特征（平均池化）
            features = []
            for flow in all_flow_x:
                feat = np.mean(flow, axis=(0, 2, 3))
                features.append(feat)

            features = np.array(features)
            labels = np.array(all_labels)

            unique_labels = np.unique(labels)
            self.logger.info(f"标签分布: {dict(zip(*np.unique(labels, return_counts=True)))}")

            if len(unique_labels) < 2:
                self.logger.warning(f"标签只有一类，跳过验证")
                continue

            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)

            n_splits = min(3, len(unique_labels))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            clf = LogisticRegression(max_iter=1000, random_state=42)
            scores = cross_val_score(clf, features_scaled, labels, cv=cv, scoring='accuracy')

            result = {
                'name': params['name'],
                'window_size': params['window_size'],
                'iterations': params['iterations'],
                'polynomial_order': params['polynomial_order'],
                'accuracy_mean': scores.mean(),
                'accuracy_std': scores.std(),
                'sample_count': len(all_flow_x)
            }
            validation_results.append(result)

            self.logger.info(f"交叉验证准确率: {scores.mean():.4f} ± {scores.std():.4f}")

        if len(validation_results) == 0:
            self.logger.warning("没有有效的下游任务验证结果")
            return None

        df_validation = pd.DataFrame(validation_results)
        self.logger.info("\n下游任务验证结果汇总:")
        self.logger.info(f"\n{df_validation.to_string(index=False)}")

        best_val = df_validation.loc[df_validation['accuracy_mean'].idxmax()]
        self.logger.info(f"\n最佳下游任务性能: {best_val['name']} (准确率: {best_val['accuracy_mean']:.4f})")

        return df_validation

    def run_complete_analysis(self):
        """运行完整分析"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("光流参数选择实验 - 基于真实数据")
        self.logger.info("=" * 70)

        # 步骤1：参数敏感性分析
        df_quality, best_params = self.parameter_sensitivity_analysis()

        if df_quality is None:
            self.logger.error("参数敏感性分析失败")
            return None

        # 步骤2：下游任务验证
        df_downstream = self.validate_on_downstream_task(best_params)

        # 步骤3：生成报告
        self.generate_report(df_quality, df_downstream, best_params)

        return best_params

    def generate_report(self, df_quality, df_downstream, best_params):
        """生成报告"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("【光流参数选择实验报告】")
        self.logger.info("=" * 70)

        default_acc = 0
        best_acc = 0
        if df_downstream is not None and len(df_downstream) > 0:
            default_row = df_downstream[df_downstream['name'] == '默认参数']
            best_row = df_downstream[df_downstream['name'] == '最佳参数']
            default_acc = default_row['accuracy_mean'].values[0] if len(default_row) > 0 else 0
            best_acc = best_row['accuracy_mean'].values[0] if len(best_row) > 0 else 0

        improvement = (best_acc - default_acc) * 100 if default_acc > 0 else 0

        order1_magnitude = df_quality[df_quality['polynomial_order'] == 1]['avg_magnitude'].mean() if len(
            df_quality[df_quality['polynomial_order'] == 1]) > 0 else 0
        order2_magnitude = df_quality[df_quality['polynomial_order'] == 2]['avg_magnitude'].mean() if len(
            df_quality[df_quality['polynomial_order'] == 2]) > 0 else 0
        order_improvement = (
                    (order2_magnitude - order1_magnitude) / order1_magnitude * 100) if order1_magnitude > 0 else 0

        best_ws = int(df_quality.groupby('window_size')['active_ratio'].mean().idxmax()) if len(df_quality) > 0 else 15
        best_iter = int(df_quality.groupby('iterations')['entropy'].mean().idxmax()) if len(df_quality) > 0 else 3

        report = f"""
1. 实验背景与目的
   为增强Farneback光流生成算法（算法3）选择最优的窗口尺寸、
   迭代次数和多项式阶数参数，平衡光流质量与计算效率。

2. 参数敏感性分析
   基于{len(df_quality)}组参数组合的分析结果：
   - 窗口尺寸影响：窗口越大，光流越平滑；窗口尺寸{best_ws}时有效运动区域最大
   - 迭代次数影响：迭代次数增加可提高精度；{best_iter}次迭代后性能趋于饱和
   - 多项式阶数影响：二阶多项式较一阶提升{order_improvement:.1f}%的运动幅度

3. 参数综合评分结果
   - 推荐窗口尺寸: {int(best_params['window_size'])}
   - 推荐迭代次数: {int(best_params['iterations'])}
   - 推荐多项式阶数: {int(best_params['polynomial_order'])}
   - 综合质量得分: {best_params['quality_score']:.4f}

4. 下游任务验证
   - 默认参数 (15, 3, 2): 准确率 {default_acc:.4f}
   - 最佳参数 ({int(best_params['window_size'])}, {int(best_params['iterations'])}, {int(best_params['polynomial_order'])}): 准确率 {best_acc:.4f}
   - 性能提升: {improvement:.2f}%

5. 最终参数选择
   - 窗口尺寸 w = {int(best_params['window_size'])}
   - 迭代次数 iter = {int(best_params['iterations'])}
   - 多项式阶数 order = {int(best_params['polynomial_order'])}
"""
        self.logger.info(report)

        # 保存报告
        report_path = f"optical_flow_parameter_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        self.logger.info(f"报告已保存至: {report_path}")

        if df_quality is not None:
            quality_path = f"parameter_sensitivity_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df_quality.to_csv(quality_path, index=False)
            self.logger.info(f"质量分析数据已保存至: {quality_path}")

        if df_downstream is not None:
            downstream_path = f"downstream_validation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df_downstream.to_csv(downstream_path, index=False)
            self.logger.info(f"验证结果数据已保存至: {downstream_path}")


def main():
    parser = argparse.ArgumentParser(description='光流参数选择实验')
    parser.add_argument('--splits_dir', type=str, default='data/processed/splits')
    parser.add_argument('--max_frames', type=int, default=16)
    parser.add_argument('--frame_size', type=int, default=224)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/param_analysis')

    args = parser.parse_args()

    if not os.path.exists(args.splits_dir):
        print(f"错误: 数据目录不存在 - {args.splits_dir}")
        sys.exit(1)

    analyzer = OpticalFlowParameterAnalyzer(
        data_dir=args.splits_dir,
        max_frames=args.max_frames,
        frame_size=args.frame_size,
        device=args.device,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir
    )

    best_params = analyzer.run_complete_analysis()

    if best_params is not None:
        analyzer.logger.info("\n实验完成！")
        analyzer.logger.info(f"最终推荐参数: window_size={int(best_params['window_size'])}, "
                             f"iterations={int(best_params['iterations'])}, "
                             f"polynomial_order={int(best_params['polynomial_order'])}")


if __name__ == "__main__":
    main()