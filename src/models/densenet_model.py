import torch.nn as nn
import torchvision.models as models

class PneumoniaDenseNet(nn.Module):
    def __init__(self, num_classes=2):
        super(PneumoniaDenseNet, self).__init__()
        # Load pretrained DenseNet121
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, num_classes)  # Replace last layer

    def forward(self, x):
        return self.model(x)
