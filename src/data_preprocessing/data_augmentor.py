import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
from tqdm import tqdm


class DataAugmentor:
    """数据增强器 - 专门用于正样本（伪造视频）增强"""

    def __init__(self):
        self.augmentations = self._get_augmentation_pipeline()

    def _get_augmentation_pipeline(self):
        """获取数据增强流水线"""
        return A.Compose([
            # 几何变换
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=5,
                p=0.3
            ),

            # 颜色变换
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=10,
                p=0.3
            ),

            # 噪声和模糊
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.GaussianBlur(blur_limit=3, p=0.2),

            # 压缩质量
            A.ImageCompression(quality_lower=80, quality_upper=100, p=0.2),
        ])

    def augment_image(self, image):
        """对单张图像进行增强"""
        augmented = self.augmentations(image=image)
        return augmented['image']

    def augment_video_frames(self, input_dir, output_dir, num_augmentations=5):
        """增强视频帧序列"""
        os.makedirs(output_dir, exist_ok=True)

        frame_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.jpg')])

        for aug_idx in range(num_augmentations):
            aug_dir = os.path.join(output_dir, f"aug_{aug_idx:02d}")
            os.makedirs(aug_dir, exist_ok=True)

            for frame_file in frame_files:
                input_path = os.path.join(input_dir, frame_file)
                output_path = os.path.join(aug_dir, frame_file)

                image = cv2.imread(input_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                augmented = self.augment_image(image)
                augmented = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

                cv2.imwrite(output_path, augmented)

        return num_augmentations