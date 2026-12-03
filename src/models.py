"""Embedding models for face recognition and deep metric learning."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)


class FaceEmbeddingNet(nn.Module):
    """Backbone neural network with projection head for hypersphere metric embeddings.

    Adapts a vision backbone (e.g. ResNet, MobileNet) to output an L2-normalized
    d-dimensional feature vector on the unit hypersphere.

    Attributes:
        backbone_name: Name of the convolutional architecture.
        embedding_dim: Dimensionality of the target metric space (d).
        backbone: The feature extraction network.
        projection_head: Linear layer mapping backbone features to embedding_dim.

    Note:
        The models backbone can be taken from torchvision,
        The following code can be used as example for resnet18.

        ```python
        import torchvision.models as models
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        ```
    """

    def __init__(
        self,
        backbone: Literal["resnet18", "mobilenet_v3_small"] = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        """Initializes FaceEmbeddingNet.

        Args:
            backbone: Choice of vision backbone ('resnet18' or 'mobilenet_v3_small').
            embedding_dim: Dimension of the output embedding vector.
            pretrained: If True, initializes with ImageNet pre-trained weights.
            freeze_backbone: If True, freezes backbone layers and trains only the head.
        """
        super().__init__()
        if backbone == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = resnet18(weights=weights)
            if freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False

            # replace the head with trainable layers
            self.backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embedding_dim)

        elif backbone == "mobilenet_v3_small":
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.backbone = mobilenet_v3_small(weights=weights)

            if freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False
            self.backbone.avgpool = nn.AdaptiveAvgPool2d(output_size=1)
            self.backbone.classifier = nn.Sequential(
                nn.Linear(self.backbone.classifier[0].in_features, 1024),
                nn.Hardswish(),
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(1024, embedding_dim),
            )
        else:
            raise ValueError(
                f"Unsupported backbone: {backbone}. \
                             Choose 'resnet18' or 'mobilenet_v3_small'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts and L2-normalizes face embeddings.

        Args:
            x: Input face images of shape (B, 3, H, W).

        Returns:
            L2-normalized embeddings of shape (B, embedding_dim).
        """
        x = self.backbone(x)
        x = F.normalize(x, p=2)
        return x
