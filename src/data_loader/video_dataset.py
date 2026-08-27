import os
import random
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

class VideoDataset(Dataset):
    """基础视频数据集 - 直接处理视频文件"""

    def __init__(self, data_dir, split='train', max_frames=16, frame_size=224, transform=None):
        """
        Args:
            data_dir: 数据目录
            split: 数据集划分 (train/val/test)
            max_frames: 每个视频采样的最大帧数
            frame_size: 帧尺寸
            transform: 数据增强
        """
        self.data_dir = data_dir
        self.split = split
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.transform = transform

        # 收集样本
        self.samples = self._load_samples()

        # 默认数据增强
        if transform is None:
            self.transform = self._get_default_transform(split)

        self.logger = logging.getLogger(__name__)
        self.logger.info(f"初始化 {split} 数据集: {len(self.samples)} 个样本")

    def _load_samples(self):
        """加载数据样本"""
        samples = []
        split_dir = os.path.join(self.data_dir, self.split)

        # 真实视频 (label 0)
        real_dir = os.path.join(split_dir, 'real')
        if os.path.exists(real_dir):
            for filename in os.listdir(real_dir):
                if self._is_video_file(filename):
                    samples.append({
                        'path': os.path.join(real_dir, filename),
                        'label': 0,
                        'filename': filename
                    })

        # 伪造视频 (label 1)
        fake_dir = os.path.join(split_dir, 'fake')
        if os.path.exists(fake_dir):
            for filename in os.listdir(fake_dir):
                if self._is_video_file(filename):
                    samples.append({
                        'path': os.path.join(fake_dir, filename),
                        'label': 1,
                        'filename': filename
                    })

        return samples

    def _is_video_file(self, filename):
        """检查是否为视频文件"""
        video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')
        return filename.lower().endswith(video_extensions)

    def _get_default_transform(self, split):
        """获取默认的数据增强"""
        if split == 'train':
            return A.Compose([
                A.Resize(self.frame_size, self.frame_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(self.frame_size, self.frame_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_path = sample['path']
        label = sample['label']

        try:
            # 提取视频帧
            frames = self._extract_frames(video_path)

            if len(frames) == 0:
                # 如果提取失败，返回空数据（在collate_fn中处理）
                return torch.zeros(0, 3, self.frame_size, self.frame_size), label, video_path

            # 应用数据增强
            processed_frames = []
            for frame in frames:
                augmented = self.transform(image=frame)
                processed_frames.append(augmented['image'])

            # 堆叠帧: [T, C, H, W]
            video_tensor = torch.stack(processed_frames)

            return video_tensor, label, video_path

        except Exception as e:
            self.logger.warning(f"处理视频失败 {video_path}: {e}")
            return torch.zeros(0, 3, self.frame_size, self.frame_size), label, video_path

    def _extract_frames(self, video_path):
        """从视频中提取帧"""
        frames = []

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return frames

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                return frames

            # 采样策略
            if total_frames <= self.max_frames:
                # 视频较短，取所有帧
                indices = range(total_frames)
            else:
                # 视频较长，均匀采样
                indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()

                if ret:
                    # 转换BGR到RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                else:
                    break

            cap.release()

        except Exception as e:
            self.logger.warning(f"提取帧失败 {video_path}: {e}")

        return frames


def collate_fn(batch):
    """自定义collate函数处理可变长度视频"""
    # 过滤掉空数据
    batch = [item for item in batch if item[0].shape[0] > 0]

    if len(batch) == 0:
        return torch.zeros(0), torch.zeros(0), []

    videos, labels, paths = zip(*batch)

    # 找到最大帧数
    max_frames = max(video.shape[0] for video in videos)

    # 填充视频到相同长度
    padded_videos = []
    for video in videos:
        if video.shape[0] < max_frames:
            # 重复最后一帧进行填充
            padding = video[-1:].repeat(max_frames - video.shape[0], 1, 1, 1)
            padded_video = torch.cat([video, padding], dim=0)
        else:
            padded_video = video
        padded_videos.append(padded_video)

    # 堆叠: [B, T, C, H, W]
    video_tensor = torch.stack(padded_videos)
    label_tensor = torch.tensor(labels)

    return video_tensor, label_tensor, list(paths)