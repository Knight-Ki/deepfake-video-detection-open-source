import psutil
import gc
import torch
import logging
from threading import Timer
import time


class MemoryManager:
    """内存管理器 - 防止训练过程中内存溢出"""

    def __init__(self, max_memory_percent=80, check_interval=30):
        self.max_memory_percent = max_memory_percent
        self.check_interval = check_interval
        self.logger = logging.getLogger(__name__)
        self.monitoring = False

    def get_memory_info(self):
        """获取内存使用信息"""
        memory = psutil.virtual_memory()
        gpu_memory = self.get_gpu_memory() if torch.cuda.is_available() else None
        return {
            'system_total': memory.total,
            'system_used': memory.used,
            'system_percent': memory.percent,
            'gpu_memory': gpu_memory
        }

    def get_gpu_memory(self):
        """获取GPU内存信息"""
        if torch.cuda.is_available():
            return {
                'allocated': torch.cuda.memory_allocated(),
                'cached': torch.cuda.memory_reserved(),
                'max_allocated': torch.cuda.max_memory_allocated()
            }
        return None

    def safe_memory_operation(self, func, *args, **kwargs):
        """安全执行内存密集型操作"""
        memory_info = self.get_memory_info()

        if memory_info['system_percent'] > self.max_memory_percent:
            self.logger.warning("内存使用过高，先清理内存...")
            self.force_cleanup()
            time.sleep(2)  # 等待清理完成

        try:
            result = func(*args, **kwargs)
            return result
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.logger.error("内存溢出，执行紧急清理...")
                self.emergency_cleanup()
                # 重试一次（添加异常捕获，避免重试失败崩溃）
                try:
                    return func(*args, **kwargs)
                except Exception as retry_e:
                    self.logger.error(f"重试失败: {str(retry_e)}")
                    raise retry_e
            else:
                raise e

    def force_cleanup(self):
        """强制内存清理"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        gc.collect()

        # 修复：避免循环删除导致的异常，添加try-except保护
        try:
            # 清理Python内部缓存（仅遍历可安全访问的对象）
            for obj in list(gc.get_objects()):  # 转换为列表避免遍历中修改集合
                try:
                    if torch.is_tensor(obj) and not obj.requires_grad:  # 只清理不需要梯度的张量
                        del obj
                except Exception:
                    pass
        except Exception as e:
            self.logger.warning(f"清理缓存时发生非致命错误: {str(e)}")

        self.logger.info("内存清理完成")

    def emergency_cleanup(self):
        """紧急内存清理"""
        self.logger.warning("执行紧急内存清理...")

        # 清理所有可能的缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        gc.collect()
        gc.collect()  # 两次确保清理

        # 强制垃圾回收（移除重复导入，优化阈值设置）
        gc.set_threshold(1000, 100, 10)  # 恢复合理阈值，避免过度消耗CPU
        gc.collect()

        self.logger.info("紧急内存清理完成")

    def start_monitoring(self):
        """开始内存监控"""
        self.monitoring = True
        self._monitor_loop()

    def stop_monitoring(self):
        """停止内存监控"""
        self.monitoring = False

    def _monitor_loop(self):
        """监控循环（修复递归调用可能导致的栈溢出）"""
        if not self.monitoring:
            return

        try:
            memory_info = self.get_memory_info()

            if memory_info['system_percent'] > 90:
                self.logger.critical(f"⚠️ 内存使用率过高: {memory_info['system_percent']}%")
                self.emergency_cleanup()
            elif memory_info['system_percent'] > 80:
                self.logger.warning(f"⚠️ 内存使用率较高: {memory_info['system_percent']}%")
                self.force_cleanup()
        except Exception as e:
            self.logger.error(f"内存监控循环出错: {str(e)}")

        # 继续监控（使用非递归方式，避免栈溢出）
        if self.monitoring:
            Timer(self.check_interval, self._monitor_loop).start()