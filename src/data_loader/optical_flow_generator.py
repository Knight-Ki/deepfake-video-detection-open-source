# 专注于内存优化和实时处理，生成数值化的光流数据供模型直接使用
import cv2
import numpy as np
import torch
import os
from tqdm import tqdm
import logging
from utils.memory_manager import MemoryManager


class OpticalFlowGenerator:
    """内存优化的实时光流生成器"""

    def __init__(self, method='farneback', max_frames=8):
        self.method = method
        self.max_frames = max_frames
        self.memory_manager = MemoryManager(max_memory_percent=80)
        self.logger = logging.getLogger(__name__)

    def compute_optical_flow(self, prev_frame, next_frame):
        """计算两帧之间的光流"""
        try:
            # 转换为灰度图
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
            next_gray = cv2.cvtColor(next_frame, cv2.COLOR_RGB2GRAY)

            if self.method == 'farneback':
                # Farneback光流 - 内存友好
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, next_gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
            else:
                # TV-L1光流 - 更精确但更耗内存
                dtvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
                flow = dtvl1.calc(prev_gray, next_gray, None)

            # 分离x,y方向
            flow_x = flow[..., 0]
            flow_y = flow[..., 1]

            # 归一化到[0,255]用于可视化
            flow_x_norm = cv2.normalize(flow_x, None, 0, 255, cv2.NORM_MINMAX)
            flow_y_norm = cv2.normalize(flow_y, None, 0, 255, cv2.NORM_MINMAX)

            # 合并为2通道图像
            flow_combined = np.stack([flow_x_norm, flow_y_norm], axis=2).astype(np.uint8)

            return flow_combined

        except Exception as e:
            self.logger.error(f"光流计算失败: {e}")
            # 返回零光流作为fallback
            h, w = prev_frame.shape[:2]
            return np.zeros((h, w, 2), dtype=np.uint8)

    def generate_flow_for_video(self, video_path, output_dir=None):
        """为单个视频生成光流（实时，不保存到磁盘）"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.logger.warning(f"无法打开视频: {video_path}")
                return None

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < 2:
                self.logger.warning(f"视频帧数不足: {video_path}")
                cap.release()
                return None

            # 采样策略
            frame_indices = self._get_sample_indices(total_frames)
            flow_frames = []
            prev_frame = None

            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()

                if not ret:
                    break

                # 转换颜色空间
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if prev_frame is not None:
                    # 计算光流
                    flow_frame = self.compute_optical_flow(prev_frame, frame_rgb)
                    flow_frames.append(flow_frame)

                    # 定期清理内存
                    if len(flow_frames) % 4 == 0:
                        self.memory_manager.force_cleanup()

                prev_frame = frame_rgb

                # 如果达到最大帧数，提前退出
                if len(flow_frames) >= self.max_frames:
                    break

            cap.release()

            if len(flow_frames) < 2:
                self.logger.warning(f"生成的光流帧数不足: {video_path}")
                return None

            # 转换为numpy数组 [T, H, W, 2]
            flow_sequence = np.stack(flow_frames, axis=0)

            self.logger.debug(f"为 {os.path.basename(video_path)} 生成 {len(flow_frames)} 个光流帧")
            return flow_sequence

        except Exception as e:
            self.logger.error(f"处理视频失败 {video_path}: {e}")
            return None

    def _get_sample_indices(self, total_frames):
        """获取采样索引"""
        if total_frames <= self.max_frames:
            return list(range(total_frames))
        else:
            # 均匀采样
            return np.linspace(0, total_frames - 1, self.max_frames, dtype=int).tolist()

    def batch_generate_flows(self, video_paths, batch_size=5):
        """批量生成光流（带内存保护）"""
        all_flows = {}

        for i in range(0, len(video_paths), batch_size):
            batch_paths = video_paths[i:i + batch_size]
            self.logger.info(f"处理批次 {i // batch_size + 1}/{(len(video_paths) - 1) // batch_size + 1}")

            for video_path in tqdm(batch_paths, desc="生成光流"):
                # 安全执行光流生成
                flow_data = self.memory_manager.safe_memory_operation(
                    self.generate_flow_for_video, video_path
                )

                if flow_data is not None:
                    all_flows[video_path] = flow_data

            # 批次结束后清理内存
            self.memory_manager.force_cleanup()

        return all_flows