import os
import random
import shutil
from tqdm import tqdm
import logging
import pandas as pd


class DataSplitter:
    """数据划分器 - 创建训练/验证/测试集"""

    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def create_splits(self, real_dir, fake_dir, output_dir, ratios=(0.7, 0.15, 0.15)):
        """
        创建数据划分

        Args:
            real_dir: 真实视频目录
            fake_dir: 伪造视频目录
            output_dir: 划分输出目录
            ratios: (train_ratio, val_ratio, test_ratio)
        """
        train_ratio, val_ratio, test_ratio = ratios

        # 创建输出目录
        split_dirs = {
            'train': os.path.join(output_dir, 'train'),
            'val': os.path.join(output_dir, 'val'),
            'test': os.path.join(output_dir, 'test')
        }

        for split_dir in split_dirs.values():
            os.makedirs(os.path.join(split_dir, 'real'), exist_ok=True)
            os.makedirs(os.path.join(split_dir, 'fake'), exist_ok=True)

        # 获取视频文件
        video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')

        real_videos = [f for f in os.listdir(real_dir) if f.lower().endswith(video_extensions)]
        fake_videos = [f for f in os.listdir(fake_dir) if f.lower().endswith(video_extensions)]

        self.logger.info(f"真实视频总数: {len(real_videos)}")
        self.logger.info(f"伪造视频总数: {len(fake_videos)}")

        # 设置随机种子保证可重复性
        random.seed(42)
        random.shuffle(real_videos)
        random.shuffle(fake_videos)

        # 计算划分点
        real_train_end = int(len(real_videos) * train_ratio)
        real_val_end = real_train_end + int(len(real_videos) * val_ratio)

        fake_train_end = int(len(fake_videos) * train_ratio)
        fake_val_end = fake_train_end + int(len(fake_videos) * val_ratio)

        # 划分真实视频
        real_splits = {
            'train': real_videos[:real_train_end],
            'val': real_videos[real_train_end:real_val_end],
            'test': real_videos[real_val_end:]
        }

        # 划分伪造视频
        fake_splits = {
            'train': fake_videos[:fake_train_end],
            'val': fake_videos[fake_train_end:fake_val_end],
            'test': fake_videos[fake_val_end:]
        }

        # 复制文件到相应目录
        self._copy_split_files(real_splits, real_dir, split_dirs, 'real')
        self._copy_split_files(fake_splits, fake_dir, split_dirs, 'fake')

        # 保存划分信息
        self._save_split_info(real_splits, fake_splits, output_dir)

        return split_dirs

    def _copy_split_files(self, splits, src_dir, split_dirs, class_name):
        """复制划分的文件到目标目录"""
        for split_name, files in splits.items():
            self.logger.info(f"复制 {class_name} {split_name} 集: {len(files)} 个文件")

            for filename in tqdm(files, desc=f"复制 {class_name} {split_name}"):
                src_path = os.path.join(src_dir, filename)
                dst_path = os.path.join(split_dirs[split_name], class_name, filename)

                try:
                    shutil.copy2(src_path, dst_path)
                except Exception as e:
                    self.logger.warning(f"复制失败 {filename}: {e}")

    def _save_split_info(self, real_splits, fake_splits, output_dir):
        """保存划分信息到CSV文件"""
        split_info = []

        for split_name in ['train', 'val', 'test']:
            for filename in real_splits[split_name]:
                split_info.append({
                    'filename': filename,
                    'split': split_name,
                    'label': 'real',
                    'label_id': 0
                })

            for filename in fake_splits[split_name]:
                split_info.append({
                    'filename': filename,
                    'split': split_name,
                    'label': 'fake',
                    'label_id': 1
                })

        # 保存到CSV
        df = pd.DataFrame(split_info)
        csv_path = os.path.join(output_dir, 'data_splits.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')

        # 打印统计信息
        self.logger.info("数据划分统计:")
        for split_name in ['train', 'val', 'test']:
            split_df = df[df['split'] == split_name]
            real_count = len(split_df[split_df['label'] == 'real'])
            fake_count = len(split_df[split_df['label'] == 'fake'])
            self.logger.info(f"{split_name}: 真实 {real_count}, 伪造 {fake_count}, 总计 {len(split_df)}")