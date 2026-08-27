import cv2
import torch
import numpy as np
from PIL import Image
import os
from tqdm import tqdm
import logging


class FaceDetector:
    """人脸检测与对齐类 - Windows优化版本"""

    def __init__(self, detector_type="mtcnn", output_size=224, margin=0.2):
        self.detector_type = detector_type
        self.output_size = output_size
        self.margin = margin
        self.logger = logging.getLogger(__name__)

        # Windows环境下优先使用MTCNN，更稳定
        if detector_type == "retinaface":
            self._init_retinaface()
        else:  # 默认使用MTCNN
            self._init_mtcnn()

    def _init_retinaface(self):
        """初始化RetinaFace检测器"""
        try:
            # Windows环境下RetinaFace可能需要额外配置
            import retinaface
            self.detector = retinaface.RetinaFace
            self.logger.info("使用RetinaFace人脸检测器")
        except ImportError:
            self.logger.warning("RetinaFace未安装，使用MTCNN")
            self._init_mtcnn()
            self.detector_type = "mtcnn"

    def _init_mtcnn(self):
        """初始化MTCNN检测器 - Windows兼容版本"""
        try:
            from facenet_pytorch import MTCNN
            # 设置设备，Windows下通常用CPU更稳定
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.detector = MTCNN(
                image_size=self.output_size,
                margin=int(self.margin * self.output_size),
                keep_all=False,
                post_process=False,
                device=device
            )
            self.logger.info(f"使用MTCNN人脸检测器，设备: {device}")
        except ImportError as e:
            raise ImportError("请安装facenet-pytorch: pip install facenet-pytorch")

    def detect_face(self, image_path):
        """检测单张图像中的人脸 - Windows路径兼容"""
        try:
            # 确保文件存在
            if not os.path.exists(image_path):
                self.logger.warning(f"图像文件不存在: {image_path}")
                return None

            if self.detector_type == "retinaface":
                return self._detect_retinaface(image_path)
            else:
                return self._detect_mtcnn(image_path)
        except Exception as e:
            self.logger.warning(f"人脸检测失败 {image_path}: {str(e)}")
            return None

    def _detect_retinaface(self, image_path):
        """使用RetinaFace检测人脸"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None

            faces = self.detector.detect_faces(img)
            if not faces:
                return None

            # 获取最大的人脸
            main_face = max(faces, key=lambda x: x['area'])
            x1, y1, x2, y2 = main_face['facial_area']

            # 添加边界
            h, w = img.shape[:2]
            x1 = max(0, int(x1 - self.margin * (x2 - x1)))
            y1 = max(0, int(y1 - self.margin * (y2 - y1)))
            x2 = min(w, int(x2 + self.margin * (x2 - x1)))
            y2 = min(h, int(y2 + self.margin * (y2 - y1)))

            face = img[y1:y2, x1:x2]
            face = cv2.resize(face, (self.output_size, self.output_size))
            return face
        except Exception as e:
            self.logger.error(f"RetinaFace检测错误: {str(e)}")
            return None

    def _detect_mtcnn(self, image_path):
        """使用MTCNN检测人脸 - 增加错误处理"""
        try:
            img = Image.open(image_path).convert('RGB')

            # MTCNN检测
            face, prob = self.detector(img, return_prob=True)

            if face is not None and prob > 0.9:
                # 转换为numpy数组并调整通道顺序
                face = face.permute(1, 2, 0).numpy() * 255
                face = face.astype(np.uint8)
                face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                return face
            return None
        except Exception as e:
            self.logger.error(f"MTCNN检测错误: {str(e)}")
            return None

    def process_video_frames(self, video_path, output_dir, max_frames=30):
        """处理视频帧并提取人脸 - Windows路径兼容"""
        try:
            # 确保输出目录存在
            os.makedirs(output_dir, exist_ok=True)

            # Windows路径处理
            video_path = os.path.normpath(video_path)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.logger.error(f"无法打开视频文件: {video_path}")
                return False

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            saved_count = 0

            # 计算采样间隔
            interval = max(1, frame_count // max_frames)

            for i in range(0, frame_count, interval):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()

                if not ret or saved_count >= max_frames:
                    break

                # 保存临时图像用于人脸检测
                temp_dir = os.path.join(output_dir, "temp")
                os.makedirs(temp_dir, exist_ok=True)
                temp_path = os.path.join(temp_dir, f"temp_{i}.jpg")
                cv2.imwrite(temp_path, frame)

                # 检测人脸
                face = self.detect_face(temp_path)
                if face is not None:
                    output_path = os.path.join(output_dir, f"face_{saved_count:04d}.jpg")
                    cv2.imwrite(output_path, face)
                    saved_count += 1

                # 删除临时文件
                if os.path.exists(temp_path):
                    os.remove(temp_path)

            # 清理临时目录
            temp_dir = os.path.join(output_dir, "temp")
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)

            cap.release()
            self.logger.info(f"视频 {os.path.basename(video_path)} 处理完成，提取 {saved_count} 张人脸")
            return saved_count > 0

        except Exception as e:
            self.logger.error(f"视频处理失败 {video_path}: {str(e)}")
            return False