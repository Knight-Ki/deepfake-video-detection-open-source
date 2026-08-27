# 专注于可视化输出，生成光流图像保存为JPG文件
import os
import cv2
import numpy as np
from tqdm import tqdm


class OpticalFlowGenerator:
    def __init__(self, method='farneback', resize=224):
        self.method = method
        self.resize = resize

    def compute_optical_flow(self, prev_frame, next_frame):
        """计算两帧之间的光流"""
        # 调整尺寸
        if self.resize:
            prev_frame = cv2.resize(prev_frame, (self.resize, self.resize))
            next_frame = cv2.resize(next_frame, (self.resize, self.resize))

        # 转换为灰度图
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

        if self.method == 'farneback':
            # Farneback光流
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
        else:
            # TV-L1光流
            tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
            flow = tvl1.calc(prev_gray, next_gray, None)

        return flow

    def flow_to_image(self, flow):
        """将光流转换为可视化的RGB图像"""
        # 计算幅度和角度
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # 将角度映射到HSV色彩空间的H通道
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

        # 转换为RGB
        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return flow_rgb

    def process_video(self, video_path, output_dir, max_flow_frames=30):
        """处理视频生成光流序列"""
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frames = []

        # 读取视频帧
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()

        if len(frames) < 2:
            return False

        # 计算光流
        flow_count = 0
        for i in range(len(frames) - 1):
            if flow_count >= max_flow_frames:
                break

            flow = self.compute_optical_flow(frames[i], frames[i + 1])
            flow_image = self.flow_to_image(flow)

            # 保存光流图像
            flow_path = os.path.join(output_dir, f'flow_{flow_count:04d}.jpg')
            cv2.imwrite(flow_path, flow_image)
            flow_count += 1

        return flow_count > 0