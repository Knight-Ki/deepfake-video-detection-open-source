import cv2
import numpy as np
import os
from tqdm import tqdm
import logging
import torch


class OpticalFlowExtractor:
    """光流提取器 - 支持多种光流算法"""

    def __init__(self, method='farneback', save_visualization=False):
        """
        Args:
            method: 光流算法 ['farneback', 'tvl1', 'deepflow', 'pcaflow']
            save_visualization: 是否保存可视化结果
        """
        self.method = method
        self.save_visualization = save_visualization
        self.logger = logging.getLogger(__name__)

    def extract_flow_batch(self, video_path, output_dir, max_frames=16):
        """从视频中提取光流序列"""
        os.makedirs(output_dir, exist_ok=True)

        # 提取视频帧
        frames = self._extract_frames(video_path, max_frames)
        if len(frames) < 2:
            self.logger.warning(f"视频帧数不足: {video_path}")
            return False

        # 计算光流
        flow_sequence = []
        for i in range(len(frames) - 1):
            flow = self._calculate_flow(frames[i], frames[i + 1])
            flow_sequence.append(flow)

            # 保存光流数据
            flow_path = os.path.join(output_dir, f"flow_{i:04d}.npy")
            np.save(flow_path, flow)

            if self.save_visualization:
                vis_path = os.path.join(output_dir, f"flow_vis_{i:04d}.jpg")
                self._save_flow_visualization(flow, vis_path)

        self.logger.info(f"提取光流完成: {len(flow_sequence)} 帧, 保存到 {output_dir}")
        return True

    def _extract_frames(self, video_path, max_frames):
        """提取视频帧"""
        frames = []
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            self.logger.error(f"无法打开视频: {video_path}")
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            return frames

        # 均匀采样帧
        interval = max(1, total_frames // max_frames)

        for i in range(0, total_frames, interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()

            if ret and len(frames) < max_frames:
                # 转换为灰度图（光流计算需要）
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(gray)
            else:
                break

        cap.release()
        return frames

    def _calculate_flow(self, prev_frame, next_frame):
        """计算两帧之间的光流"""
        if self.method == 'farneback':
            return self._farneback_flow(prev_frame, next_frame)
        elif self.method == 'tvl1':
            return self._tvl1_flow(prev_frame, next_frame)
        elif self.method == 'deepflow':
            return self._deepflow_flow(prev_frame, next_frame)
        else:
            self.logger.warning(f"未知的光流方法: {self.method}, 使用默认farneback")
            return self._farneback_flow(prev_frame, next_frame)

    def _farneback_flow(self, prev, next):
        """Farneback光流算法 - 快速且效果好"""
        flow = cv2.calcOpticalFlowFarneback(
            prev, next, None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        return flow

    def _tvl1_flow(self, prev, next):
        """TV-L1光流算法 - 更精确但较慢"""
        # 创建TV-L1光流对象
        tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
        flow = tvl1.calc(prev, next, None)
        return flow

    def _deepflow_flow(self, prev, next):
        """DeepFlow算法 - 深度学习方法"""
        deepflow = cv2.optflow.createOptFlow_DeepFlow()
        flow = deepflow.calc(prev, next, None)
        return flow

    def _save_flow_visualization(self, flow, save_path):
        """保存光流可视化"""
        # 将光流转换为HSV图像用于可视化
        h, w = flow.shape[:2]
        fx, fy = flow[:, :, 0], flow[:, :, 1]

        # 计算幅度和角度
        magnitude, angle = cv2.cartToPolar(fx, fy)

        # 创建HSV图像
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2  # 色调
        hsv[..., 1] = 255  # 饱和度
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # 亮度

        # 转换为BGR并保存
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.imwrite(save_path, bgr)

    def load_flow_sequence(self, flow_dir):
        """加载光流序列"""
        flow_files = sorted([f for f in os.listdir(flow_dir) if f.endswith('.npy')])
        flow_sequence = []

        for flow_file in flow_files:
            flow_path = os.path.join(flow_dir, flow_file)
            flow = np.load(flow_path)
            flow_sequence.append(flow)

        return flow_sequence


class FlowDataGenerator:
    """批量光流数据生成器"""

    def __init__(self, config):
        self.config = config
        self.flow_extractor = OpticalFlowExtractor(
            method=config['preprocessing']['optical_flow']['method']
        )
        self.logger = logging.getLogger(__name__)

    def generate_flow_for_dataset(self, video_dir, output_base_dir):
        """为整个数据集生成光流数据"""
        video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')

        if not os.path.exists(video_dir):
            self.logger.error(f"视频目录不存在: {video_dir}")
            return

        videos = [f for f in os.listdir(video_dir) if f.lower().endswith(video_extensions)]
        self.logger.info(f"找到 {len(videos)} 个视频文件")

        success_count = 0
        for video_file in tqdm(videos, desc="生成光流数据"):
            video_path = os.path.join(video_dir, video_file)
            video_name = os.path.splitext(video_file)[0]
            output_dir = os.path.join(output_base_dir, video_name)

            try:
                success = self.flow_extractor.extract_flow_batch(
                    video_path,
                    output_dir,
                    max_frames=self.config['preprocessing']['optical_flow'].get('max_frames', 16)
                )
                if success:
                    success_count += 1
            except Exception as e:
                self.logger.error(f"处理视频失败 {video_file}: {e}")

        self.logger.info(f"光流生成完成: {success_count}/{len(videos)} 成功")
        return success_count