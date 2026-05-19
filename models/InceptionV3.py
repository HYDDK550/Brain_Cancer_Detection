from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3


def inceptionv3(num_classes=1000, pretrained=False):
    """Create an InceptionV3 classifier model.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to load torchvision pretrained weights.
    """
    weights = Inception_V3_Weights.DEFAULT if pretrained else None
    model = inception_v3(weights=weights, aux_logits=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
