import os
import cv2
import mediapipe as mp
import numpy as np
import json
from tqdm import tqdm


class KeypointsExtractor:
    def __init__(self, method='mediapipe', num_points=468):
        self.method = method
        self.num_points = num_points

        if method == 'mediapipe':
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )

    def extract_mediapipe_keypoints(self, image):
        """使用MediaPipe提取面部关键点"""
        results = self.face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            return None

        keypoints = []
        for landmark in results.multi_face_landmarks[0].landmark:
            keypoints.append({
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z
            })

        return keypoints

    def process_video(self, video_path, output_dir, max_frames=30):
        """处理视频提取关键点序列"""
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count > max_frames:
            interval = max(1, frame_count // max_frames)
        else:
            interval = 1

        keypoints_sequence = []
        frame_idx = 0
        saved_frames = 0

        while cap.isOpened() and saved_frames < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % interval == 0:
                if self.method == 'mediapipe':
                    keypoints = self.extract_mediapipe_keypoints(frame)
                    if keypoints:
                        keypoints_sequence.append(keypoints)
                        saved_frames += 1

            frame_idx += 1

        cap.release()

        # 保存关键点序列
        if keypoints_sequence:
            output_path = os.path.join(output_dir, 'keypoints.json')
            with open(output_path, 'w') as f:
                json.dump(keypoints_sequence, f, indent=2)
            return True

        return False