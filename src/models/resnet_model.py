import torch.nn as nn
import torchvision.models as models

class PneumoniaResNet(nn.Module):
    def __init__(self, num_classes=2):
        super(PneumoniaResNet, self).__init__()
        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)  # Replace last layer

    def forward(self, x):
        return self.model(x)
