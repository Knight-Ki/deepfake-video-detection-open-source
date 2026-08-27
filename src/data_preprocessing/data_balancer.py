import os
import shutil
import random
import cv2
import numpy as np
from tqdm import tqdm
import logging
from .data_augmentor import DataAugmentor


class DataBalancer:
    """正确的数据平衡器 - 增强少数类（真实视频）"""

    def __init__(self, config):
        self.config = config
        self.augmentor = DataAugmentor()
        self.logger = logging.getLogger(__name__)

    def analyze_data_distribution(self, real_dir, fake_dir):
        """分析数据分布"""
        video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')

        real_videos = [f for f in os.listdir(real_dir) if f.lower().endswith(video_extensions)]
        fake_videos = [f for f in os.listdir(fake_dir) if f.lower().endswith(video_extensions)]

        self.logger.info(f"真实视频数量: {len(real_videos)}")
        self.logger.info(f"伪造视频数量: {len(fake_videos)}")

        if real_videos:
            ratio = len(fake_videos) / len(real_videos)
            self.logger.info(f"当前比例: 1:{ratio:.2f}")
        else:
            self.logger.error("没有找到真实视频！")

        return len(real_videos), len(fake_videos), real_videos, fake_videos

    def balance_data(self, raw_real_dir, raw_fake_dir, output_dir, strategy="augment_real"):
        """
        平衡数据到1:1比例

        Args:
            strategy: 平衡策略
                - "augment_real": 增强真实视频（推荐）
                - "downsample_fake": 下采样伪造视频
                - "hybrid": 混合策略
        """
        real_count, fake_count, real_videos, fake_videos = self.analyze_data_distribution(raw_real_dir, raw_fake_dir)

        if real_count == 0:
            raise ValueError("未找到真实视频，请检查数据路径")

        # 创建输出目录
        balanced_real_dir = os.path.normpath(os.path.join(output_dir, "real"))
        balanced_fake_dir = os.path.normpath(os.path.join(output_dir, "fake"))
        os.makedirs(balanced_real_dir, exist_ok=True)
        os.makedirs(balanced_fake_dir, exist_ok=True)

        self.logger.info(f"使用平衡策略: {strategy}")

        if strategy == "augment_real":
            self._augment_real_strategy(raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                                        real_videos, fake_videos, real_count, fake_count)
        elif strategy == "downsample_fake":
            self._downsample_fake_strategy(raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                                           real_videos, fake_videos, real_count)
        elif strategy == "hybrid":
            self._hybrid_strategy(raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                                  real_videos, fake_videos, real_count, fake_count)
        else:
            raise ValueError(f"不支持的平衡策略: {strategy}")

        # 验证最终分布
        self._validate_balance(balanced_real_dir, balanced_fake_dir)

        return balanced_real_dir, balanced_fake_dir

    def _augment_real_strategy(self, raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                               real_videos, fake_videos, real_count, fake_count):
        """策略1：增强真实视频到与伪造视频相同数量"""
        self.logger.info("使用策略：增强真实视频")

        # 计算需要增强的数量
        augmentation_needed = fake_count - real_count
        self.logger.info(f"需要增强的真实视频数量: {augmentation_needed}")

        # 第一步：复制所有原始真实视频
        self.logger.info("复制原始真实视频...")
        for i, video in enumerate(tqdm(real_videos, desc="复制真实视频")):
            src = os.path.join(raw_real_dir, video)
            dst = os.path.join(balanced_real_dir, f"real_orig_{i:04d}_{video}")
            shutil.copy2(src, dst)

        # 第二步：增强真实视频
        if augmentation_needed > 0:
            self._augment_real_videos(
                raw_real_dir,
                balanced_real_dir,
                real_videos,
                augmentation_needed
            )

        # 第三步：复制所有伪造视频（不增强）
        self.logger.info("复制伪造视频...")
        for i, video in enumerate(tqdm(fake_videos, desc="复制伪造视频")):
            src = os.path.join(raw_fake_dir, video)
            dst = os.path.join(balanced_fake_dir, f"fake_{i:04d}_{video}")
            shutil.copy2(src, dst)

    def _downsample_fake_strategy(self, raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                                  real_videos, fake_videos, real_count):
        """策略2：下采样伪造视频到与真实视频相同数量"""
        self.logger.info("使用策略：下采样伪造视频")

        # 随机选择与真实视频数量相同的伪造视频
        selected_fake_videos = random.sample(fake_videos, real_count)

        # 复制所有真实视频
        self.logger.info("复制真实视频...")
        for i, video in enumerate(tqdm(real_videos, desc="复制真实视频")):
            src = os.path.join(raw_real_dir, video)
            dst = os.path.join(balanced_real_dir, f"real_{i:04d}_{video}")
            shutil.copy2(src, dst)

        # 复制选中的伪造视频
        self.logger.info("复制选中的伪造视频...")
        for i, video in enumerate(tqdm(selected_fake_videos, desc="复制伪造视频")):
            src = os.path.join(raw_fake_dir, video)
            dst = os.path.join(balanced_fake_dir, f"fake_{i:04d}_{video}")
            shutil.copy2(src, dst)

    def _hybrid_strategy(self, raw_real_dir, raw_fake_dir, balanced_real_dir, balanced_fake_dir,
                         real_videos, fake_videos, real_count, fake_count):
        """策略3：混合策略 - 部分增强真实视频，部分下采样伪造视频"""
        self.logger.info("使用策略：混合策略")

        # 目标数量取中间值
        target_count = (real_count + fake_count) // 2
        self.logger.info(f"目标每类视频数量: {target_count}")

        # 增强真实视频到目标数量
        real_augmentation_needed = target_count - real_count
        if real_augmentation_needed > 0:
            self.logger.info(f"需要增强的真实视频数量: {real_augmentation_needed}")

            # 复制所有原始真实视频
            for i, video in enumerate(real_videos):
                src = os.path.join(raw_real_dir, video)
                dst = os.path.join(balanced_real_dir, f"real_orig_{i:04d}_{video}")
                shutil.copy2(src, dst)

            # 增强真实视频
            self._augment_real_videos(raw_real_dir, balanced_real_dir, real_videos, real_augmentation_needed)
        else:
            # 如果真实视频已经足够，随机选择目标数量
            selected_real_videos = random.sample(real_videos, target_count)
            for i, video in enumerate(selected_real_videos):
                src = os.path.join(raw_real_dir, video)
                dst = os.path.join(balanced_real_dir, f"real_{i:04d}_{video}")
                shutil.copy2(src, dst)

        # 下采样伪造视频到目标数量
        selected_fake_videos = random.sample(fake_videos, target_count)
        for i, video in enumerate(selected_fake_videos):
            src = os.path.join(raw_fake_dir, video)
            dst = os.path.join(balanced_fake_dir, f"fake_{i:04d}_{video}")
            shutil.copy2(src, dst)

    def _augment_real_videos(self, raw_dir, output_dir, video_list, needed_count):
        """增强真实视频以增加正样本数量"""
        self.logger.info(f"开始增强 {needed_count} 个真实视频...")

        # 临时目录用于处理帧
        temp_dir = os.path.normpath(os.path.abspath("./temp_frames"))
        os.makedirs(temp_dir, exist_ok=True)

        augmented_count = 0
        video_idx = 0

        pbar = tqdm(total=needed_count, desc="增强真实视频")

        while augmented_count < needed_count and video_idx < len(video_list) * 10:
            # 循环使用原始视频
            video_file = video_list[video_idx % len(video_list)]
            video_path = os.path.join(raw_dir, video_file)

            # 提取视频帧
            frames_dir = os.path.join(temp_dir, f"frames_{video_idx}")
            success = self._extract_video_frames(video_path, frames_dir)

            if success:
                # 创建增强版本
                aug_video_path = os.path.join(output_dir, f"real_aug_{augmented_count:04d}_{video_file}")
                success = self._create_augmented_video(frames_dir, aug_video_path)

                if success:
                    augmented_count += 1
                    pbar.update(1)

            # 清理临时文件
            if os.path.exists(frames_dir):
                shutil.rmtree(frames_dir)

            video_idx += 1

        pbar.close()

        # 清理临时目录
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        self.logger.info(f"成功增强 {augmented_count} 个真实视频")

    def _extract_video_frames(self, video_path, output_dir, max_frames=15):
        """提取视频帧 - 减少帧数以加快处理速度"""
        try:
            os.makedirs(output_dir, exist_ok=True)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return False

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if frame_count == 0:
                cap.release()
                return False

            interval = max(1, frame_count // max_frames)
            saved_count = 0

            for i in range(0, frame_count, interval):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()

                if not ret or saved_count >= max_frames:
                    break

                output_path = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
                success = cv2.imwrite(output_path, frame)
                if success:
                    saved_count += 1

            cap.release()
            return saved_count > 0

        except Exception as e:
            self.logger.error(f"提取视频帧失败 {video_path}: {str(e)}")
            return False

    def _create_augmented_video(self, frames_dir, output_path, fps=15):
        """从增强的帧创建视频 - 降低fps以减小文件大小"""
        try:
            frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
            frame_files.sort()

            if not frame_files:
                return False

            # 读取第一帧获取尺寸
            first_frame_path = os.path.join(frames_dir, frame_files[0])
            first_frame = cv2.imread(first_frame_path)
            if first_frame is None:
                return False

            height, width = first_frame.shape[:2]

            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            if not out.isOpened():
                self.logger.error(f"无法创建视频文件: {output_path}")
                return False

            # 应用增强并写入帧
            for frame_file in frame_files:
                frame_path = os.path.join(frames_dir, frame_file)
                frame = cv2.imread(frame_path)

                if frame is not None:
                    # 应用数据增强
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    augmented = self.augmentor.augment_image(frame_rgb)
                    augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

                    out.write(augmented_bgr)

            out.release()
            self.logger.debug(f"增强视频创建成功: {os.path.basename(output_path)}")
            return True

        except Exception as e:
            self.logger.error(f"创建增强视频失败: {str(e)}")
            return False

    def _validate_balance(self, real_dir, fake_dir):
        """验证平衡结果"""
        video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')

        final_real = len([f for f in os.listdir(real_dir) if f.lower().endswith(video_extensions)])
        final_fake = len([f for f in os.listdir(fake_dir) if f.lower().endswith(video_extensions)])

        self.logger.info("=" * 50)
        self.logger.info("平衡结果验证:")
        self.logger.info(f"真实视频: {final_real} 个")
        self.logger.info(f"伪造视频: {final_fake} 个")

        if final_real > 0 and final_fake > 0:
            ratio = final_fake / final_real
            self.logger.info(f"最终比例: 1:{ratio:.2f}")

            if abs(ratio - 1.0) < 0.1:  # 允许10%的误差
                self.logger.info("✓ 数据平衡成功！")
            else:
                self.logger.warning("⚠ 数据平衡未达到理想比例")
        else:
            self.logger.error("✗ 数据平衡失败")

        self.logger.info("=" * 50)