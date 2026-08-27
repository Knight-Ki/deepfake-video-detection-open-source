import torch
from torch.utils.data import DataLoader
import logging


class SafeVideoDataLoader:
    """内存安全的视频数据加载器"""

    def __init__(self, dataset, batch_size=2, max_workers=0, prefetch_factor=2):
        self.dataset = dataset
        self.batch_size = batch_size
        self.max_workers = max_workers
        # 修复：单进程（num_workers=0）时强制设为None，避免参数冲突
        self.prefetch_factor = prefetch_factor if max_workers > 0 else None
        self.logger = logging.getLogger(__name__)

        # 延迟导入以避免循环导入
        from utils.memory_manager import MemoryManager
        self.memory_manager = MemoryManager()

        # 根据可用内存自动调整参数
        self._auto_adjust_parameters()

    def _auto_adjust_parameters(self):
        """根据内存情况自动调整参数"""
        memory_info = self.memory_manager.get_memory_info()
        available_memory_gb = (memory_info['system_total'] - memory_info['system_used']) / (1024 ** 3)

        self.logger.info(f"可用内存: {available_memory_gb:.1f}GB")

        # 根据可用内存调整批次大小
        if available_memory_gb < 4:
            self.batch_size = 1
            # 适配：单进程时prefetch_factor设为None
            self.prefetch_factor = 1 if self.max_workers > 0 else None
            self.logger.warning("内存较低，使用小批次大小: 1")
        elif available_memory_gb < 8:
            self.batch_size = 2
            # 适配：单进程时prefetch_factor设为None
            self.prefetch_factor = 1 if self.max_workers > 0 else None
            self.logger.info("中等内存，使用批次大小: 2")
        else:
            self.batch_size = min(4, self.batch_size)
            # 适配：单进程时prefetch_factor设为None
            self.prefetch_factor = 2 if self.max_workers > 0 else None
            self.logger.info("充足内存，使用批次大小: 4")

    def _collate_wrapper(self, batch):
        """可pickle的collate函数包装器（替换lambda）"""
        from data_loader.video_dataset import collate_fn
        return self.memory_manager.safe_memory_operation(collate_fn, batch)

    def get_loader(self):
        """获取安全的数据加载器"""
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate_wrapper,  # 用类方法替换lambda
            num_workers=self.max_workers,
            prefetch_factor=self.prefetch_factor,
            pin_memory=True if torch.cuda.is_available() else False  # GPU时启用pin_memory加速
        )

    def safe_collate_fn(self, batch, collate_fn):
        """安全的数据组合函数"""
        return self.memory_manager.safe_memory_operation(collate_fn, batch)