# efficient_multimodal_transformer.py
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
import logging
import timm


class EfficientMultimodalTransformer(nn.Module):
    """
    高效多模态Transformer - 专门为超越单模态性能设计
    简化版，避免过拟合，增强特征融合
    """

    def __init__(self, num_classes=2, pretrained=True,
                 appearance_dim=384, motion_dim=256,  # 增加RGB维度
                 fusion_dim=512, num_heads=8, num_layers=3,  # 增加融合维度和层数
                 dropout=0.3):  # 增加dropout防过拟合
        super(EfficientMultimodalTransformer, self).__init__()

        self.logger = logging.getLogger(__name__)

        # ==================== 1. 特征提取器（升级版） ====================
        # RGB分支 - 使用更强大的EfficientNet-B3
        self.rgb_backbone = timm.create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )
        rgb_channels = 1536  # EfficientNet-B3的输出通道

        # 光流分支 - ResNet34（更大容量）
        self.flow_backbone = timm.create_model(
            'resnet34',
            pretrained=False,
            num_classes=0,
            global_pool=''
        )
        # 修改第一层以接受2通道输入
        self.flow_backbone.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        flow_channels = 512

        # 如果预训练，加载部分权重
        if pretrained:
            pretrained_dict = timm.create_model('resnet34', pretrained=True).state_dict()
            model_dict = self.flow_backbone.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                               if k in model_dict and not k.startswith('conv1')}
            model_dict.update(pretrained_dict)
            self.flow_backbone.load_state_dict(model_dict, strict=False)

        # ==================== 2. 自适应池化 ====================
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # ==================== 3. 特征投影 ====================
        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_channels, appearance_dim),
            nn.LayerNorm(appearance_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(appearance_dim, appearance_dim),  # 增加一层
            nn.LayerNorm(appearance_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.flow_proj = nn.Sequential(
            nn.Linear(flow_channels, motion_dim),
            nn.LayerNorm(motion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(motion_dim, motion_dim),
            nn.LayerNorm(motion_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # ==================== 4. 双路交叉注意力融合 ====================
        # 第一路：RGB->Flow注意力
        self.rgb_to_flow_attention = nn.MultiheadAttention(
            embed_dim=appearance_dim,
            num_heads=num_heads // 2,
            dropout=dropout,
            batch_first=True
        )

        # 第二路：Flow->RGB注意力
        self.flow_to_rgb_attention = nn.MultiheadAttention(
            embed_dim=motion_dim,
            num_heads=num_heads // 2,
            dropout=dropout,
            batch_first=True
        )

        # 自适应特征门控
        self.gate_network = nn.Sequential(
            nn.Linear(appearance_dim + motion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 2),
            nn.Softmax(dim=-1)
        )

        # 特征交互增强模块
        self.feature_interaction = nn.Sequential(
            nn.Linear(appearance_dim + motion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU()
        )

        # 残差连接
        self.rgb_residual = nn.Linear(appearance_dim, fusion_dim)
        self.flow_residual = nn.Linear(motion_dim, fusion_dim)

        # ==================== 5. 时序融合（增强） ====================
        # 相对位置编码
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, fusion_dim) * 0.02)

        # 多层Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=num_heads,
            dim_feedforward=fusion_dim * 4,  # 增大前馈网络
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.temporal_fusion = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 时序注意力池化
        self.temporal_attention = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, 1),
            nn.Softmax(dim=1)
        )

        # ==================== 6. 分类头（多层次） ====================
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(128, num_classes)
        )

        # 辅助分类器（用于中间监督）
        self.aux_classifier1 = nn.Linear(fusion_dim, num_classes)
        self.aux_classifier2 = nn.Linear(fusion_dim, num_classes)

        # 初始化权重
        self._initialize_weights()

        self.logger.info(f"初始化增强多模态Transformer: RGB维度={appearance_dim}, Flow维度={motion_dim}")
        self.logger.info(f"融合维度={fusion_dim}, 头数={num_heads}, 层数={num_layers}")

    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def extract_features(self, x, modality='rgb'):
        """提取单帧特征"""
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)

        if modality == 'rgb':
            features = self.rgb_backbone(x_flat)
        else:  # flow
            features = self.flow_backbone(x_flat)

        # 全局池化
        features = self.pool(features).squeeze(-1).squeeze(-1)

        # 投影
        if modality == 'rgb':
            features = self.rgb_proj(features)
        else:
            features = self.flow_proj(features)

        return features.view(B, T, -1)

    def multimodal_fusion(self, rgb_features, flow_features):
        """增强版多模态融合"""
        B, T, _ = rgb_features.shape

        # 1. 双向交叉注意力
        # RGB关注Flow
        rgb_enhanced, _ = self.rgb_to_flow_attention(
            rgb_features, flow_features, flow_features
        )

        # Flow关注RGB
        flow_enhanced, _ = self.flow_to_rgb_attention(
            flow_features, rgb_features, rgb_features
        )

        # 2. 自适应门控融合
        combined = torch.cat([rgb_enhanced, flow_enhanced], dim=-1)
        gate_weights = self.gate_network(combined)  # [B, T, 2]

        rgb_weight = gate_weights[..., 0:1]
        flow_weight = gate_weights[..., 1:2]

        # 3. 加权融合 + 残差
        weighted_rgb = rgb_enhanced * rgb_weight
        weighted_flow = flow_enhanced * flow_weight

        # 残差连接
        rgb_res = self.rgb_residual(rgb_features)
        flow_res = self.flow_residual(flow_features)

        weighted_rgb = weighted_rgb + rgb_res
        weighted_flow = weighted_flow + flow_res

        # 4. 特征交互
        combined_features = torch.cat([weighted_rgb, weighted_flow], dim=-1)
        fused_features = self.feature_interaction(combined_features)

        return fused_features, gate_weights

    def forward(self, rgb_frames, flow_frames=None):
        """
        前向传播
        Args:
            rgb_frames: [B, T, 3, H, W]
            flow_frames: [B, T, 2, H, W] (可选)
        """
        B, T, _, H, W = rgb_frames.shape

        # 1. 提取RGB特征
        rgb_features = self.extract_features(rgb_frames, modality='rgb')

        # 2. 多模态融合
        if flow_frames is not None and flow_frames.numel() > 0:
            flow_features = self.extract_features(flow_frames, modality='flow')
            fused_features, gate_weights = self.multimodal_fusion(rgb_features, flow_features)
        else:
            # 仅使用RGB特征
            fused_features = rgb_features
            gate_weights = None

        # 3. 时序融合
        # 位置编码
        pos_emb = self.pos_encoding[:, :T, :].expand(B, T, -1)
        fused_features = fused_features + pos_emb

        # Transformer编码
        temporal_features = self.temporal_fusion(fused_features)

        # 4. 注意力池化（而不仅仅是均值）
        attention_weights = self.temporal_attention(temporal_features)  # [B, T, 1]
        global_feature = torch.sum(temporal_features * attention_weights, dim=1)  # [B, D]

        # 5. 分类
        final_output = self.classifier(global_feature)

        # 6. 辅助输出（训练时使用）
        if self.training and gate_weights is not None:
            # 中间特征分类器
            mid_feature1 = temporal_features.mean(dim=1)
            mid_feature2 = fused_features.mean(dim=1)

            aux_output1 = self.aux_classifier1(mid_feature1)
            aux_output2 = self.aux_classifier2(mid_feature2)

            return final_output, aux_output1, aux_output2, gate_weights

        return final_output