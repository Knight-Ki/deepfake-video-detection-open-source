# enhanced_multimodal_dataset.py
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import cv2
import numpy as np
import logging
import os
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2


class EnhancedMultimodalDataset(Dataset):
    """增强版多模态数据集 - 高质量光流生成 + 强数据增强"""

    def __init__(self, data_dir, split='train', max_frames=16, frame_size=224,
                 use_flow=True, flow_method='enhanced_farneback', strong_augmentation=True):
        """
        Args:
            flow_method:
                'farneback': 标准Farneback
                'enhanced_farneback': 增强版Farneback（推荐）
                'sparse': 稀疏光流（更快）
            strong_augmentation: 是否使用强数据增强
        """
        from .video_dataset import VideoDataset
        self.rgb_dataset = VideoDataset(data_dir, split, max_frames, frame_size)
        self.use_flow = use_flow
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.flow_method = flow_method
        self.strong_augmentation = strong_augmentation
        self.logger = logging.getLogger(__name__)

        # 数据增强管道
        if strong_augmentation:
            try:
                # 尝试新版本 API
                self.train_transform = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.Rotate(limit=15, p=0.3),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
                    # 修复：兼容不同版本的 RandomResizedCrop
                    self._create_random_resized_crop(frame_size, frame_size),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
            except Exception as e:
                self.logger.warning(f"使用新版本 API 失败: {e}，尝试旧版本 API")
                # 使用旧版本兼容的 API
                self.train_transform = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.Rotate(limit=15, p=0.3),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
                    A.RandomResizedCrop(height=frame_size, width=frame_size, scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.5),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
        else:
            self.train_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

        # 验证/测试变换
        self.val_transform = A.Compose([
            A.Resize(height=frame_size, width=frame_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        self.transform = self.train_transform if split == 'train' else self.val_transform

        # 预计算关键点检测器（用于稀疏光流）
        if flow_method == 'sparse':
            self.feature_params = dict(
                maxCorners=200,
                qualityLevel=0.01,
                minDistance=10,
                blockSize=7
            )
            self.lk_params = dict(
                winSize=(15, 15),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
            )

        # 缓存系统
        self.flow_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.max_cache_size = 200  # 增加缓存大小

        self.logger.info(f"初始化增强多模态数据集: {len(self.rgb_dataset)} 样本")
        self.logger.info(f"光流方法: {flow_method}, 最大帧数: {max_frames}, 强增强: {strong_augmentation}")

    def _create_random_resized_crop(self, height, width):
        """创建兼容不同版本的 RandomResizedCrop"""
        import inspect
        import albumentations as A

        # 检查 RandomResizedCrop 的参数
        sig = inspect.signature(A.RandomResizedCrop.__init__)
        params = list(sig.parameters.keys())

        # 检查是否有 size 参数（新版本）
        if 'size' in params:
            # 新版本 API: size=(height, width)
            return A.RandomResizedCrop(
                size=(height, width),
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                p=0.5
            )
        else:
            # 旧版本 API: height, width
            return A.RandomResizedCrop(
                height=height,
                width=width,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                p=0.5
            )

    def __len__(self):
        return len(self.rgb_dataset)

    def __getitem__(self, idx):
        # 获取RGB数据
        rgb_frames, label, video_path = self.rgb_dataset[idx]

        if rgb_frames.shape[0] == 0:
            return self._empty_flow_return()

        # 确保RGB帧数正确
        rgb_frames = self._ensure_frame_count(rgb_frames, self.max_frames)

        # 应用数据增强
        augmented_frames = []
        for i in range(rgb_frames.shape[0]):
            frame = rgb_frames[i].permute(1, 2, 0).numpy()
            frame = frame * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            frame = np.clip(frame * 255, 0, 255).astype(np.uint8)

            # 应用增强
            augmented = self.transform(image=frame)['image']
            augmented_frames.append(augmented)

        rgb_frames = torch.stack(augmented_frames)

        if self.use_flow:
            # 检查缓存
            cache_key = f"{video_path}_{self.flow_method}_{self.max_frames}_{self.strong_augmentation}"
            if cache_key in self.flow_cache:
                self.cache_hits += 1
                flow_frames = self.flow_cache[cache_key]
            else:
                self.cache_misses += 1
                # 生成高质量光流（使用增强后的帧）
                flow_frames = self._generate_enhanced_optical_flow(rgb_frames, video_path)
                # 缓存
                if len(self.flow_cache) < self.max_cache_size:
                    self.flow_cache[cache_key] = flow_frames

            # 定期打印缓存统计
            if (self.cache_hits + self.cache_misses) % 200 == 0:
                hit_rate = self.cache_hits / max(1, self.cache_hits + self.cache_misses)
                self.logger.info(f"光流缓存命中率: {hit_rate:.2%} "
                                 f"({self.cache_hits}/{self.cache_hits + self.cache_misses})")

            return rgb_frames, flow_frames, label, video_path
        else:
            return rgb_frames, label, video_path

    def _empty_flow_return(self):
        """返回空数据"""
        if self.use_flow:
            return (
                torch.zeros(self.max_frames, 3, self.frame_size, self.frame_size),
                torch.zeros(self.max_frames, 2, self.frame_size, self.frame_size),
                0, ""
            )
        else:
            return torch.zeros(self.max_frames, 3, self.frame_size, self.frame_size), 0, ""

    def _ensure_frame_count(self, tensor, target_frames):
        """确保张量有正确的帧数"""
        current_frames = tensor.shape[0]
        if current_frames == target_frames:
            return tensor
        elif current_frames < target_frames:
            # 使用最后一帧填充
            last_frame = tensor[-1:].clone()
            padding = last_frame.repeat(target_frames - current_frames, 1, 1, 1)
            return torch.cat([tensor, padding], dim=0)
        else:
            return tensor[:target_frames]

    def _generate_enhanced_optical_flow(self, rgb_tensor, video_path):
        """生成高质量光流"""
        try:
            timesteps, C, H, W = rgb_tensor.shape
            flow_frames = []

            # 转换并预处理帧
            frames_processed = []
            for i in range(timesteps):
                # 反归一化并转换为OpenCV格式
                frame = rgb_tensor[i].permute(1, 2, 0).numpy()
                frame = frame * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)

                # 转换为灰度并增强
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

                # 直方图均衡化增强对比度
                gray = cv2.equalizeHist(gray)

                # 轻度高斯模糊减少噪声
                gray = cv2.GaussianBlur(gray, (3, 3), 0)

                frames_processed.append(gray)

            # 根据方法选择光流算法
            if self.flow_method == 'enhanced_farneback':
                flow_frames = self._compute_enhanced_farneback(frames_processed)
            elif self.flow_method == 'sparse':
                flow_frames = self._compute_sparse_flow(frames_processed)
            else:  # farneback
                flow_frames = self._compute_standard_farneback(frames_processed)

            # 转换为tensor
            if flow_frames:
                flow_sequence = torch.stack(flow_frames)
                return self._ensure_frame_count(flow_sequence, timesteps)
            else:
                return torch.zeros(timesteps, 2, self.frame_size, self.frame_size)

        except Exception as e:
            self.logger.warning(f"光流生成失败 {video_path}: {e}")
            return torch.zeros(self.max_frames, 2, self.frame_size, self.frame_size)

    def _compute_standard_farneback(self, gray_frames):
        """标准Farneback光流"""
        flow_frames = []

        for i in range(len(gray_frames) - 1):
            flow = cv2.calcOpticalFlowFarneback(
                prev=gray_frames[i],
                next=gray_frames[i + 1],
                flow=None,
                pyr_scale=0.5,
                levels=2,
                winsize=15,
                iterations=2,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )

            # 调整尺寸并转换为tensor
            flow_resized = cv2.resize(flow, (self.frame_size, self.frame_size))
            flow_tensor = torch.from_numpy(flow_resized).permute(2, 0, 1).float()
            flow_tensor = flow_tensor / 50.0  # 归一化

            flow_frames.append(flow_tensor)

        return flow_frames

    def _compute_enhanced_farneback(self, gray_frames):
        """增强版Farneback光流 - 针对DeepFake优化"""
        flow_frames = []

        for i in range(len(gray_frames) - 1):
            # 增强参数设置
            flow = cv2.calcOpticalFlowFarneback(
                prev=gray_frames[i],
                next=gray_frames[i + 1],
                flow=None,
                pyr_scale=0.5,
                levels=4,  # 增加金字塔层数以捕捉更大运动
                winsize=25,  # 增大窗口
                iterations=3,  # 增加迭代次数
                poly_n=7,  # 增大邻域
                poly_sigma=1.5,  # 增大标准差
                flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
            )

            # 后处理：去除噪声
            flow_x = cv2.medianBlur(flow[..., 0].astype(np.float32), 3)
            flow_y = cv2.medianBlur(flow[..., 1].astype(np.float32), 3)
            flow_clean = np.stack([flow_x, flow_y], axis=2)

            # 自适应归一化
            flow_magnitude = np.sqrt(flow_clean[..., 0] ** 2 + flow_clean[..., 1] ** 2)
            if flow_magnitude.max() > 0:
                flow_clean = flow_clean / (flow_magnitude.max() + 1e-6)

            # 调整尺寸并转换为tensor
            flow_resized = cv2.resize(flow_clean, (self.frame_size, self.frame_size))
            flow_tensor = torch.from_numpy(flow_resized).permute(2, 0, 1).float()

            flow_frames.append(flow_tensor)

        return flow_frames

    def _compute_sparse_flow(self, gray_frames):
        """稀疏光流（更快）"""
        flow_frames = []

        for i in range(len(gray_frames) - 1):
            # 检测特征点
            p0 = cv2.goodFeaturesToTrack(gray_frames[i], mask=None, **self.feature_params)

            if p0 is not None:
                # 计算稀疏光流
                p1, st, err = cv2.calcOpticalFlowPyrLK(
                    gray_frames[i], gray_frames[i + 1], p0, None, **self.lk_params
                )

                # 选择好的点
                good_new = p1[st == 1]
                good_old = p0[st == 1]

                # 创建密集光流场
                flow = np.zeros((gray_frames[i].shape[0], gray_frames[i].shape[1], 2), dtype=np.float32)

                # 计算每个点的运动向量
                for new, old in zip(good_new, good_old):
                    a, b = new.ravel()
                    c, d = old.ravel()

                    # 将稀疏向量插值到密集网格
                    x, y = int(c), int(d)
                    if 0 <= x < flow.shape[1] and 0 <= y < flow.shape[0]:
                        flow[y, x, 0] = a - c
                        flow[y, x, 1] = b - d

                # 高斯滤波平滑
                flow = cv2.GaussianBlur(flow, (5, 5), 0)
            else:
                flow = np.zeros((gray_frames[i].shape[0], gray_frames[i].shape[1], 2), dtype=np.float32)

            # 调整尺寸并转换为tensor
            flow_resized = cv2.resize(flow, (self.frame_size, self.frame_size))
            flow_tensor = torch.from_numpy(flow_resized).permute(2, 0, 1).float()
            flow_tensor = flow_tensor / 20.0  # 归一化

            flow_frames.append(flow_tensor)

        return flow_frames

    def clear_cache(self):
        """清空缓存"""
        self.flow_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.logger.info("光流缓存已清空")