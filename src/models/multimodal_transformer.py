import torch
import torch.nn as nn
import torchvision.models as models
import logging
import gc  # 显式导入垃圾回收模块


class SafeMultimodalTransformer(nn.Module):
    """内存安全的多模态Transformer模型"""

    def __init__(self, num_classes=2, pretrained=True,
                 appearance_dim=512, motion_dim=512,
                 transformer_dim=256, num_heads=8, num_layers=4):
        super(SafeMultimodalTransformer, self).__init__()

        self.logger = logging.getLogger(__name__)

        # 修复：调整MemoryManager导入路径（确保与项目结构一致）
        try:
            # 尝试相对路径导入（推荐）
            from ..utils.memory_manager import MemoryManager
        except ImportError:
            # 尝试绝对路径导入
            import sys
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            src_path = os.path.join(current_dir, '../../')  # 定位到src目录
            sys.path.insert(0, src_path)
            from utils.memory_manager import MemoryManager

        self.memory_manager = MemoryManager()

        # 外观特征提取器 (RGB) - 轻量化处理
        if pretrained:
            self.appearance_backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.appearance_backbone = models.resnet18(weights=None)

        # 移除最后的分类层，保留特征提取部分
        self.appearance_features = nn.Sequential(*list(self.appearance_backbone.children())[:-1])
        appearance_output_dim = 512  # ResNet18输出维度固定

        # 运动特征提取器 (光流) - 适配2通道输入
        if pretrained:
            self.motion_backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            # 调整输入通道为2（光流x,y分量）
            self.motion_backbone.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        else:
            self.motion_backbone = models.resnet18(weights=None)
            self.motion_backbone.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.motion_features = nn.Sequential(*list(self.motion_backbone.children())[:-1])
        motion_output_dim = 512  # ResNet18输出维度固定

        # 特征投影层（降低维度减少内存占用）
        self.appearance_proj = nn.Linear(appearance_output_dim, appearance_dim)
        self.motion_proj = nn.Linear(motion_output_dim, motion_dim)

        # 新增：特征统一到transformer_dim维度（关键修复）
        self.unify_proj = nn.Linear(max(appearance_dim, motion_dim), transformer_dim)

        # 模态融合的Transformer编码器 - 控制复杂度
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=transformer_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 分类头（轻量化设计）
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 128),
            nn.ReLU(inplace=True),  # inplace=True节省内存
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        # 模态类型嵌入（区分RGB和光流特征）- 维度改为transformer_dim
        self.appearance_type_embedding = nn.Parameter(torch.randn(1, 1, transformer_dim))
        self.motion_type_embedding = nn.Parameter(torch.randn(1, 1, transformer_dim))

        # 位置编码（捕捉时序信息）- 维度改为transformer_dim
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, transformer_dim))  # 支持最大100帧

        self.logger.info("多模态Transformer模型初始化完成（内存优化版）")

    def safe_forward(self, rgb_frames, flow_frames=None):
        """安全的前向传播，带内存保护机制"""
        try:
            # 前向传播前检查并清理内存
            self.memory_manager._check_memory()
            output = self.forward(rgb_frames, flow_frames)
            # 前向传播后清理临时变量
            gc.collect()
            return output
        except Exception as e:
            self.logger.error(f"安全前向传播失败: {e}")
            # 发生异常时紧急清理内存
            self.memory_manager.emergency_cleanup()
            raise  # 重新抛出异常供上层处理

    def forward(self, rgb_frames, flow_frames=None):
        """
        前向传播逻辑
        Args:
            rgb_frames: [B, T, 3, H, W] RGB帧序列
            flow_frames: [B, T, 2, H, W] 光流帧序列 (可选)
        """
        batch_size, timesteps, C, H, W = rgb_frames.shape

        # 处理外观特征（RGB）
        rgb_flat = rgb_frames.view(batch_size * timesteps, C, H, W)  # [B*T, 3, H, W]
        appearance_feats = self.appearance_features(rgb_flat)  # [B*T, 512, 1, 1]
        appearance_feats = appearance_feats.view(appearance_feats.size(0), -1)  # [B*T, 512]
        appearance_feats = self.appearance_proj(appearance_feats)  # [B*T, appearance_dim]
        appearance_feats = appearance_feats.view(batch_size, timesteps, -1)  # [B, T, appearance_dim]

        # 清理临时变量
        del rgb_flat

        # 处理运动特征（光流，可选）
        if flow_frames is not None and flow_frames.numel() > 0:
            flow_flat = flow_frames.view(batch_size * timesteps, 2, H, W)  # [B*T, 2, H, W]
            motion_feats = self.motion_features(flow_flat)  # [B*T, 512, 1, 1]
            motion_feats = motion_feats.view(motion_feats.size(0), -1)  # [B*T, 512]
            motion_feats = self.motion_proj(motion_feats)  # [B*T, motion_dim]
            motion_feats = motion_feats.view(batch_size, timesteps, -1)  # [B, T, motion_dim]

            # 融合外观和运动特征序列
            all_feats = torch.cat([appearance_feats, motion_feats], dim=1)  # [B, 2*T, max(appearance_dim, motion_dim)]
            seq_length = 2 * timesteps

            # 清理临时变量
            del flow_flat, motion_feats
        else:
            all_feats = appearance_feats  # 仅使用外观特征
            seq_length = timesteps

        # 关键修复：统一特征维度到transformer_dim
        all_feats = self.unify_proj(all_feats)  # [B, seq_len, transformer_dim]

        # 添加模态类型编码（区分RGB和光流）
        if flow_frames is not None and flow_frames.numel() > 0:
            appearance_type_emb = self.appearance_type_embedding.expand(batch_size, timesteps, -1)  # [B, T, transformer_dim]
            motion_type_emb = self.motion_type_embedding.expand(batch_size, timesteps, -1)  # [B, T, transformer_dim]
            type_embeddings = torch.cat([appearance_type_emb, motion_type_emb], dim=1)  # [B, 2*T, transformer_dim]
            all_feats = all_feats + type_embeddings  # 特征 + 类型编码（维度一致）

            # 清理临时变量
            del appearance_type_emb, motion_type_emb, type_embeddings

        # 添加位置编码（捕捉时序信息）- 维度已统一
        pos_emb = self.pos_encoding[:, :seq_length, :].expand(batch_size, seq_length, -1)  # [B, seq_len, transformer_dim]
        all_feats = all_feats + pos_emb  # 特征 + 位置编码（维度一致）

        # 清理临时变量
        del pos_emb

        # Transformer编码融合特征
        transformer_out = self.transformer_encoder(all_feats)  # [B, 2*T, transformer_dim]

        # 全局平均池化获取全局特征
        global_feature = transformer_out.mean(dim=1)  # [B, transformer_dim]

        # 清理临时变量
        del all_feats, transformer_out

        # 分类预测
        output = self.classifier(global_feature)  # [B, num_classes]

        # 清理临时变量
        del global_feature

        return output