import os
import yaml
from ..utils import create_directories


class Config:
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self._setup_paths()

    def _load_config(self, config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def _setup_paths(self):
        """设置路径并创建目录"""
        data_cfg = self.config['data']
        prep_cfg = self.config['preprocessing']

        # 数据路径
        self.raw_real_dir = os.path.join(data_cfg['raw_dir'], 'real')
        self.raw_fake_dir = os.path.join(data_cfg['raw_dir'], 'fake')

        # 处理后的数据路径
        self.processed_dir = data_cfg['processed_dir']
        self.face_dir = os.path.join(self.processed_dir, 'faces')
        self.flow_dir = os.path.join(self.processed_dir, 'optical_flow')
        self.keypoints_dir = os.path.join(self.processed_dir, 'keypoints')

        # 创建目录
        dirs_to_create = [
            self.processed_dir,
            self.face_dir,
            self.flow_dir,
            self.keypoints_dir,
            os.path.join(data_cfg['root_dir'], 'splits')
        ]
        create_directories(dirs_to_create)

    def __getitem__(self, key):
        return self.config[key]

    def get(self, key, default=None):
        return self.config.get(key, default)