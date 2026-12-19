# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : model.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Neural network definitions: TinyCNN, StringNet (ordinal CORAL head + coverage head), ResNet-18 baselines.
# Inputs  : none (definitions only)
# Outputs : PyTorch modules built by build()
# Usage   : imported by cnn_core.py and 1_cnn_predict.py
# ==================================================================================================
"""Image models for print-level stringing severity (ordered classes: low < medium < high).

TinyCNN     v1 baseline (38,915 parameters, 128 x 100 input); unchanged weights layout.
StringNet   proposed severity network at the native 250 x 200 crop: a backbone, average + max pooling
            (thin, sparse strings), an ordinal CORAL head (rank-consistent thresholds) and an auxiliary
            head that regresses the camera's gap coverage (share of the tower gap holding strings).
            Backbones: a compact SE-residual CNN trained from scratch, or ImageNet ResNet-18.
ResNet18TL  ImageNet-pretrained ResNet-18 fine-tuned end to end with a plain softmax (reference).
Every model returns a dict: 'logits' (3-class) or 'ordinal' (2 threshold logits), and optionally 'coverage'.
"""
import torch
from torch import nn

CLASSES = ['low', 'medium', 'high']
SIZE = (128, 100)        # TinyCNN input (W, H), as in v1
FULL_SIZE = (250, 200)   # native crop (W, H)


# Small CNN of the earlier project version (about 39 k parameters).
class TinyCNN(nn.Module):
    # Three convolution-pooling stages and a linear classifier.
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, 64), nn.ReLU(), nn.Dropout(.25), nn.Linear(64, 3))

    # Class logits of a batch of grayscale photos.
    def forward(self, x):
        return {'logits': self.head(self.features(x))}


# Squeeze-and-excitation block: re-weights channels by global context.
class SqueezeExcite(nn.Module):
    # Channel gate: global pooling, bottleneck, sigmoid.
    def __init__(self, c, r=8):
        super().__init__()
        h = max(c // r, 8)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, h, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(h, c, 1), nn.Sigmoid())

    # Scale each channel by its gate.
    def forward(self, x):
        return x * self.gate(x)


# Residual block with two 3 x 3 convolutions and squeeze-and-excitation.
class ResBlock(nn.Module):
    # Main path, optional projection shortcut and output activation.
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), SqueezeExcite(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))
        self.act = nn.ReLU(inplace=True)

    # Residual sum followed by the activation.
    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class CompactBackbone(nn.Module):
    """Compact SE-residual CNN trained from scratch on the native 250 x 200 grayscale crop (128 output channels)."""
    channels = 128

    # Stem and residual stages of the compact backbone trained from scratch.
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))   # 100 x 125
        self.blocks = nn.Sequential(
            ResBlock(32, 48, 2),                          # 50 x 63
            ResBlock(48, 96, 2), ResBlock(96, 96, 1),     # 25 x 32
            ResBlock(96, 128, 2), ResBlock(128, 128, 1))  # 13 x 16

    # Feature map of a batch of photos.
    def forward(self, x):
        return self.blocks(self.stem(x))


class ResNetBackbone(nn.Module):
    """ImageNet-pretrained ResNet-18 up to layer4 (512 channels, stride 32); grayscale is repeated to RGB."""
    channels = 512

    # ImageNet ResNet-18 without its classifier, with ImageNet normalisation of grayscale input.
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    # Feature map of a batch of grayscale photos, repeated to three channels.
    def forward(self, x):
        return self.body((x.expand(-1, 3, -1, -1) - self.mean) / self.std)


class StringNet(nn.Module):
    """Severity network: backbone -> [global average ‖ global max] pooling -> 128-d neck -> heads.
    head: 'ordinal' (CORAL, rank-consistent) or 'ce' (softmax); aux: add the gap-coverage regression head.
    backbone: 'compact' (from scratch, ~0.9 M parameters) or 'resnet18' (ImageNet-pretrained, ~11 M)."""

    # StringNet: backbone, average+max pooling, 128-unit neck, ordinal or softmax head, optional coverage head.
    def __init__(self, head='ordinal', aux=True, backbone='compact', dropout=.3, pretrained=True):
        super().__init__()
        self.head_type, self.aux = head, aux
        self.backbone = CompactBackbone() if backbone == 'compact' else ResNetBackbone(pretrained)
        c = self.backbone.channels
        self.neck = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c, 128), nn.ReLU(inplace=True))
        if head == 'ordinal':
            self.rank = nn.Linear(128, 1, bias=False)   # shared severity score g(x)
            # Thresholds b1 > b2 by construction: b2 = b1 - softplus(gap), initial gap 2 (medium band never collapses).
            self.b1 = nn.Parameter(torch.tensor(1.))
            self.gap = nn.Parameter(torch.tensor(1.8546))
        else:
            self.cls = nn.Linear(128, 3)
        if aux:
            self.coverage = nn.Linear(128, 1)

    # Backbone feature map (used for Grad-CAM).
    def feature_map(self, x):
        return self.backbone(x)

    # The two ordered CORAL thresholds b1 and b2 = b1 - softplus(gap).
    def thresholds(self):
        return torch.stack([self.b1, self.b1 - nn.functional.softplus(self.gap)])

    # Class probabilities (ordinal or softmax), the severity score and the coverage estimate.
    def forward(self, x):
        f = self.feature_map(x)
        z = self.neck(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))
        out = {}
        if self.head_type == 'ordinal':
            g = self.rank(z)
            out['ordinal'] = g + self.thresholds()
            out['severity_score'] = g[:, 0]
        else:
            out['logits'] = self.cls(z)
        if self.aux:
            out['coverage'] = self.coverage(z)[:, 0]
        return out


# Plain ImageNet ResNet-18 with a softmax head (transfer-learning baseline).
class ResNet18TL(nn.Module):
    # ImageNet ResNet-18 body with a new 3-class linear layer.
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        self.backbone, self.fc = net, nn.Linear(512, 3)   # 'backbone' gets the base LR, the new fc a higher one
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    # Class logits of a batch of grayscale photos.
    def forward(self, x):
        return {'logits': self.fc(self.backbone((x.expand(-1, 3, -1, -1) - self.mean) / self.std))}


# Build a model by architecture name, head type and auxiliary head.
def build(arch, head='ce', aux=False, pretrained=True):
    if arch == 'tiny':
        return TinyCNN()
    if arch == 'stringnet':                       # compact backbone from scratch
        return StringNet(head=head, aux=aux, backbone='compact')
    if arch == 'stringnet_r18':                   # same heads on the pretrained ResNet-18 backbone
        return StringNet(head=head, aux=aux, backbone='resnet18', pretrained=pretrained)
    if arch == 'resnet18':                        # plain transfer-learning reference (softmax on average pooling)
        return ResNet18TL(pretrained=pretrained)
    raise ValueError(arch)


def class_probs(out):
    """3-class probabilities from either head. CORAL: p(low)=1-s1, p(med)=s1-s2, p(high)=s2, with s2<=s1."""
    if 'ordinal' in out:
        s = torch.sigmoid(out['ordinal'].float())
        s1, s2 = s[:, 0], torch.minimum(s[:, 1], s[:, 0])
        return torch.stack([1 - s1, s1 - s2, s2], 1)
    return out['logits'].float().softmax(1)


# Number of trainable parameters.
def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
