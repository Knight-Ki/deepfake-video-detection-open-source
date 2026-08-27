import os
import sys
import logging
import yaml
import argparse

# 修复导入路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_preprocessing.data_balancer import DataBalancer
    from data_preprocessing.face_detector import FaceDetector

    print("模块导入成功！")
except ImportError as e:
    print(f"导入错误: {e}")
    sys.exit(1)


def setup_logging():
    """设置日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'phase1_fixed.log'), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='修正版：数据平衡与预处理')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='配置文件路径')
    parser.add_argument('--strategy', type=str, default='augment_real',
                        choices=['augment_real', 'downsample_fake', 'hybrid'],
                        help='平衡策略: augment_real(推荐), downsample_fake, hybrid')
    args = parser.parse_args()

    # 设置日志
    logger = setup_logging()
    logger.info("开始修正版数据平衡处理...")

    # 加载配置
    config = load_config(args.config)

    # 创建数据平衡器
    balancer = DataBalancer(config)

    # 原始数据路径
    raw_data_path = config['data']['raw_data_path']
    raw_real_dir = os.path.join(raw_data_path, config['data']['real_class'])
    raw_fake_dir = os.path.join(raw_data_path, config['data']['fake_class'])

    # 平衡数据输出路径
    balanced_output_dir = os.path.join(config['data']['processed_data_path'], 'balanced_fixed')

    # 执行数据平衡
    logger.info(f"使用平衡策略: {args.strategy}")
    balanced_real_dir, balanced_fake_dir = balancer.balance_data(
        raw_real_dir, raw_fake_dir, balanced_output_dir, strategy=args.strategy
    )

    logger.info("数据平衡完成！")

    # 询问是否进行人脸检测
    try:
        do_face_detection = input("\n是否进行人脸检测？(y/n, 默认n): ").lower().strip()
        if do_face_detection == 'y':
            logger.info("开始人脸检测...")
            face_detector = FaceDetector(
                detector_type=config['preprocessing']['face_detection']['detector'],
                output_size=config['preprocessing']['face_detection']['output_size'],
                margin=config['preprocessing']['face_detection']['margin']
            )

            # 处理平衡后的视频
            for video_class in ['real', 'fake']:
                video_dir = balanced_real_dir if video_class == 'real' else balanced_fake_dir
                output_faces_dir = os.path.join(
                    config['data']['processed_data_path'],
                    'faces_fixed',
                    video_class
                )
                os.makedirs(output_faces_dir, exist_ok=True)

                video_extensions = ('.mp4', '.avi', '.mov', '.wmv', '.mkv')
                videos = [f for f in os.listdir(video_dir) if f.lower().endswith(video_extensions)]
                logger.info(f"处理{video_class}视频的人脸检测，共{len(videos)}个视频")

                for video_file in videos:
                    video_path = os.path.join(video_dir, video_file)
                    video_output_dir = os.path.join(output_faces_dir, os.path.splitext(video_file)[0])

                    success = face_detector.process_video_frames(video_path, video_output_dir)
                    if not success:
                        logger.warning(f"视频人脸检测失败: {video_file}")
    except Exception as e:
        logger.info("跳过人脸检测")

    logger.info("修正版数据处理全部完成！")


if __name__ == "__main__":
    main()