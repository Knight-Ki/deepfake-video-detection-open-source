import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
import logging
from .video_dataset import VideoDataset


class MultimodalDataset(Dataset):
    """多模态数据集 - 实时生成光流"""

    def __init__(self, data_dir, split='train', max_frames=8, frame_size=224, use_flow=True):
        # 修复：移除不支持的参数，只保留支持的参数
        self.rgb_dataset = VideoDataset(data_dir, split, max_frames, frame_size)
        self.use_flow = use_flow
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.logger = logging.getLogger(__name__)

        self.logger.info(f"初始化多模态数据集: {len(self.rgb_dataset)} 样本, 使用光流: {use_flow}")

    def __len__(self):
        return len(self.rgb_dataset)

    def __getitem__(self, idx):
        # 获取RGB数据
        rgb_frames, label, video_path = self.rgb_dataset[idx]

        if rgb_frames.shape[0] == 0:  # 空数据
            if self.use_flow:
                return (torch.zeros(self.max_frames, 3, self.frame_size, self.frame_size),
                        torch.zeros(self.max_frames, 2, self.frame_size, self.frame_size),
                        label, video_path)
            else:
                return rgb_frames, label, video_path

        # 确保RGB帧数正确
        rgb_frames = self._ensure_frame_count(rgb_frames, self.max_frames)

        if self.use_flow:
            # 生成光流
            flow_frames = self._generate_optical_flow(rgb_frames)
            return rgb_frames, flow_frames, label, video_path
        else:
            return rgb_frames, label, video_path

    def _ensure_frame_count(self, tensor, target_frames):
        """确保张量有正确的帧数"""
        current_frames = tensor.shape[0]
        if current_frames == target_frames:
            return tensor
        elif current_frames < target_frames:
            # 复制最后一帧填充
            padding = tensor[-1:].repeat(target_frames - current_frames, 1, 1, 1)
            return torch.cat([tensor, padding], dim=0)
        else:
            # 截取前target_frames帧
            return tensor[:target_frames]

    def _generate_optical_flow(self, rgb_tensor):
        """从RGB tensor生成光流"""
        try:
            timesteps, C, H, W = rgb_tensor.shape
            flow_frames = []

            # 转换回numpy用于光流计算
            frames_np = []
            for i in range(timesteps):
                frame = rgb_tensor[i].permute(1, 2, 0).numpy()
                # 反归一化
                frame = frame * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                frames_np.append(gray)

            # 计算相邻帧之间的光流
            for i in range(timesteps - 1):
                flow = cv2.calcOpticalFlowFarneback(
                    prev=frames_np[i],
                    next=frames_np[i + 1],
                    flow=None,
                    pyr_scale=0.5,
                    levels=2,
                    winsize=15,
                    iterations=2,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0
                )

                # 调整尺寸和格式
                flow_resized = cv2.resize(flow, (self.frame_size, self.frame_size))
                flow_tensor = torch.from_numpy(flow_resized).permute(2, 0, 1).float()
                flow_tensor = flow_tensor / 50.0  # 归一化
                flow_frames.append(flow_tensor)

            # 确保光流帧数与RGB相同
            if flow_frames:
                flow_sequence = torch.stack(flow_frames)
                return self._ensure_frame_count(flow_sequence, timesteps)
            else:
                return torch.zeros(timesteps, 2, self.frame_size, self.frame_size)

        except Exception as e:
            self.logger.warning(f"光流生成失败: {e}")
            return torch.zeros(self.max_frames, 2, self.frame_size, self.frame_size)


class CachedMultimodalDataset(MultimodalDataset):
    """带缓存的多模态数据集"""

    def __init__(self, data_dir, split='train', max_frames=8, frame_size=224, use_flow=True):
        # 修复：直接传递参数，不使用**kwargs
        super().__init__(data_dir, split, max_frames, frame_size, use_flow)
        self.flow_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.max_cache_size = 50

    def __getitem__(self, idx):
        # 获取RGB数据
        rgb_frames, label, video_path = self.rgb_dataset[idx]

        if rgb_frames.shape[0] == 0:  # 空数据
            if self.use_flow:
                return (torch.zeros(self.max_frames, 3, self.frame_size, self.frame_size),
                        torch.zeros(self.max_frames, 2, self.frame_size, self.frame_size),
                        label, video_path)
            else:
                return rgb_frames, label, video_path

        # 确保RGB帧数正确
        rgb_frames = self._ensure_frame_count(rgb_frames, self.max_frames)

        if self.use_flow:
            # 检查缓存
            if video_path in self.flow_cache:
                self.cache_hits += 1
                flow_frames = self.flow_cache[video_path]
            else:
                self.cache_misses += 1
                # 生成光流
                flow_frames = self._generate_optical_flow(rgb_frames)
                # 添加到缓存（如果缓存未满）
                if len(self.flow_cache) < self.max_cache_size:
                    self.flow_cache[video_path] = flow_frames

            # 定期打印缓存统计
            total_requests = self.cache_hits + self.cache_misses
            if total_requests > 0 and total_requests % 100 == 0:
                hit_rate = self.cache_hits / total_requests
                self.logger.info(f"光流缓存命中率: {hit_rate:.2f} ({self.cache_hits}/{total_requests})")

            return rgb_frames, flow_frames, label, video_path
        else:
            return rgb_frames, label, video_path


def multimodal_collate_fn(batch):
    """多模态数据的collate函数"""
    if not batch:
        return torch.zeros(0), torch.zeros(0), torch.zeros(0), []

    # 检测是否为多模态数据
    has_flow = len(batch[0]) == 4  # (rgb, flow, label, path)

    if has_flow:
        # 多模态数据
        rgb_batch, flow_batch, labels, paths = [], [], [], []

        for rgb, flow, label, path in batch:
            rgb_batch.append(rgb)
            flow_batch.append(flow)
            labels.append(label)
            paths.append(path)

        try:
            rgb_tensor = torch.stack(rgb_batch)  # [B, T, C, H, W]
            flow_tensor = torch.stack(flow_batch)  # [B, T, 2, H, W]
            label_tensor = torch.tensor(labels)

            return rgb_tensor, flow_tensor, label_tensor, paths
        except Exception as e:
            logging.getLogger(__name__).error(f"多模态批次堆叠失败: {e}")
            # 应急返回
            return (torch.zeros(1, 8, 3, 224, 224),
                    torch.zeros(1, 8, 2, 224, 224),
                    torch.tensor([0]), [""])
    else:
        # 单模态数据
        rgb_batch, labels, paths = [], [], []

        for rgb, label, path in batch:
            rgb_batch.append(rgb)
            labels.append(label)
            paths.append(path)

        try:
            rgb_tensor = torch.stack(rgb_batch)
            label_tensor = torch.tensor(labels)
            return rgb_tensor, label_tensor, paths
        except Exception as e:
            logging.getLogger(__name__).error(f"单模态批次堆叠失败: {e}")
            return torch.zeros(1, 8, 3, 224, 224), torch.tensor([0]), [""]