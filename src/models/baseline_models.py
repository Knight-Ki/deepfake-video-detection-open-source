import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ResNet18_Weights, EfficientNet_B0_Weights, EfficientNet_B3_Weights


class AppearanceBaseline(nn.Module):
    """基准模型1：表观特征（RGB帧）"""

    def __init__(self, num_classes=2, pretrained=True, lstm_hidden=512, lstm_layers=1):
        super(AppearanceBaseline, self).__init__()

        # 使用预训练的ResNet50作为特征提取器
        if pretrained:
            self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            self.backbone = models.resnet50(weights=None)

        # 移除最后的分类层
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])

        # 获取特征维度
        self.feature_dim = self.backbone.fc.in_features

        # LSTM用于时序建模
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=False
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(lstm_hidden, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # x shape: [B, T, C, H, W]
        batch_size, timesteps, C, H, W = x.shape

        # 重塑为 [B*T, C, H, W]
        x = x.view(batch_size * timesteps, C, H, W)

        # 提取特征 [B*T, feature_dim]
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)

        # 重塑回 [B, T, feature_dim]
        features = features.view(batch_size, timesteps, -1)

        # LSTM处理时序 [B, T, hidden_dim]
        lstm_out, (hidden, cell) = self.lstm(features)

        # 取最后一个时间步的输出 [B, hidden_dim]
        last_output = lstm_out[:, -1, :]

        # 分类 [B, num_classes]
        output = self.classifier(last_output)

        return output


class SimpleCNNBaseline(nn.Module):
    """简化版CNN基准（训练更快）"""

    def __init__(self, num_classes=2, pretrained=True):
        super(SimpleCNNBaseline, self).__init__()

        # 使用预训练的ResNet18（更轻量）
        if pretrained:
            self.backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.resnet18(weights=None)

        # 移除最后的分类层
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        self.feature_dim = self.backbone.fc.in_features

        # 全局平均池化 + 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x shape: [B, T, C, H, W]
        batch_size, timesteps, C, H, W = x.shape

        # 重塑为 [B*T, C, H, W]
        x = x.view(batch_size * timesteps, C, H, W)

        # 提取特征
        features = self.feature_extractor(x)

        # 分类
        output = self.classifier(features)

        # 重塑为 [B, T, num_classes] 然后取平均
        output = output.view(batch_size, timesteps, -1)
        output = output.mean(dim=1)  # [B, num_classes]

        return output


class TwoStreamBaseline(nn.Module):
    """双流基准模型（后期融合）"""

    def __init__(self, num_classes=2, pretrained=True):
        super(TwoStreamBaseline, self).__init__()

        # 外观流（RGB）
        if pretrained:
            self.appearance_stream = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.appearance_stream = models.resnet18(weights=None)

        # 运动流（光流 - 需要调整第一层输入通道）
        if pretrained:
            self.motion_stream = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            # 调整第一层卷积的输入通道（从3通道改为2通道，对应光流的x,y方向）
            self.motion_stream.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        else:
            self.motion_stream = models.resnet18(weights=None)
            self.motion_stream.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 获取特征维度
        appearance_features = 512  # ResNet18最后的特征维度
        motion_features = 512

        # 融合分类器
        self.fusion_classifier = nn.Sequential(
            nn.Linear(appearance_features + motion_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, rgb_frames, flow_frames=None):
        # rgb_frames: [B, T, 3, H, W] RGB帧序列
        # flow_frames: [B, T, 2, H, W] 光流帧序列 (可选)

        batch_size, timesteps, C, H, W = rgb_frames.shape

        # 处理外观流
        rgb_flat = rgb_frames.view(batch_size * timesteps, C, H, W)
        appearance_features = self.appearance_stream(rgb_flat)
        appearance_features = appearance_features.view(batch_size, timesteps, -1)
        appearance_features = appearance_features.mean(dim=1)  # [B, features]

        if flow_frames is not None:
            # 处理运动流
            flow_flat = flow_frames.view(batch_size * timesteps, 2, H, W)
            motion_features = self.motion_stream(flow_flat)
            motion_features = motion_features.view(batch_size, timesteps, -1)
            motion_features = motion_features.mean(dim=1)  # [B, features]

            # 特征融合
            fused_features = torch.cat([appearance_features, motion_features], dim=1)
        else:
            # 如果没有光流，只使用外观特征
            fused_features = appearance_features

        # 分类
        output = self.fusion_classifier(fused_features)

        return output


class RGBOnlyModel(nn.Module):
    """单模态RGB模型 - 仅使用RGB外观特征"""

    def __init__(self, num_classes=2, pretrained=True, backbone='resnet18'):
        super(RGBOnlyModel, self).__init__()

        self.backbone_name = backbone

        # 选择骨干网络
        if backbone == 'resnet18':
            if pretrained:
                self.backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.resnet18(weights=None)
            self.feature_dim = 512
            # 移除最后的分类层
            self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])

        elif backbone == 'resnet50':
            if pretrained:
                self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            else:
                self.backbone = models.resnet50(weights=None)
            self.feature_dim = 2048
            # 移除最后的分类层
            self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])

        elif backbone == 'efficientnet':
            if pretrained:
                self.backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.efficientnet_b0(weights=None)
            self.feature_dim = 1280
            # EfficientNet的特征提取器
            self.feature_extractor = nn.Sequential(
                self.backbone.features,
                self.backbone.avgpool
            )

        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        print(f"Initialized RGBOnlyModel with {backbone}, feature_dim: {self.feature_dim}")

    def forward(self, x):
        # x shape: [B, T, C, H, W] - 仅RGB输入
        batch_size, timesteps, C, H, W = x.shape

        # 重塑为 [B*T, C, H, W]
        x = x.view(batch_size * timesteps, C, H, W)

        # 提取特征
        features = self.feature_extractor(x)

        # 分类
        output = self.classifier(features)

        # 重塑为 [B, T, num_classes] 然后取平均
        output = output.view(batch_size, timesteps, -1)
        output = output.mean(dim=1)  # [B, num_classes]

        return output

    def get_representation(self, x):
        """获取视频的特征表示（用于可视化或分析）"""
        batch_size, timesteps, C, H, W = x.shape
        x = x.view(batch_size * timesteps, C, H, W)
        features = self.feature_extractor(x)
        features = features.view(batch_size, timesteps, -1)
        return features.mean(dim=1)  # [B, feature_dim]


class FlowOnlyModel(nn.Module):
    """单模态光流模型 - 仅使用光流运动特征"""

    def __init__(self, num_classes=2, pretrained=True, backbone='resnet18'):
        super(FlowOnlyModel, self).__init__()

        self.backbone_name = backbone

        # 选择骨干网络
        if backbone == 'resnet18':
            if pretrained:
                self.backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.resnet18(weights=None)
            self.feature_dim = 512
        elif backbone == 'resnet50':
            if pretrained:
                self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            else:
                self.backbone = models.resnet50(weights=None)
            self.feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # 调整第一层卷积的输入通道（从3通道改为2通道，对应光流的x,y方向）
        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            2,  # 输入通道改为2（光流x,y）
            original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None
        )

        # 移除最后的分类层
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])

        # 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        print(f"Initialized FlowOnlyModel with {backbone}, feature_dim: {self.feature_dim}")

    def forward(self, x):
        # x shape: [B, T, 2, H, W] - 光流输入 (x, y方向)
        batch_size, timesteps, C, H, W = x.shape

        # 重塑为 [B*T, 2, H, W]
        x = x.view(batch_size * timesteps, C, H, W)

        # 提取特征
        features = self.feature_extractor(x)

        # 分类
        output = self.classifier(features)

        # 重塑为 [B, T, num_classes] 然后取平均
        output = output.view(batch_size, timesteps, -1)
        output = output.mean(dim=1)  # [B, num_classes]

        return output

    def get_representation(self, x):
        """获取光流的特征表示"""
        batch_size, timesteps, C, H, W = x.shape
        x = x.view(batch_size * timesteps, C, H, W)
        features = self.feature_extractor(x)
        features = features.view(batch_size, timesteps, -1)
        return features.mean(dim=1)  # [B, feature_dim]