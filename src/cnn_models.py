# -*- coding: utf-8 -*-
"""
@author: jm
"""

import torch.nn as nn
from torchvision import models


class SpectroVGG(nn.Module):
    """
    Implements VGG to classify vehicles based on mel-spectrograms. 

    Reference:
        https://pytorch.org/hub/pytorch_vision_vgg/

    Attributes:
        num_classes (int, optional): number of vehicle classes. Defaults to 4.



    """

    def __init__(self, num_classes=4):
        """
        Initializes the neural network layers.

        Args:
            num_classes (int, optional): number of vehicle classes. Defaults to 4.

        Returns:
            None.

        """

        super(SpectroVGG, self).__init__()

        self.model = models.vgg11(weights=None, num_classes=num_classes)

        # adjust the first layer to work with 1-channel spectrograms
        self.model.features[0] = nn.Conv2d(1, 64, 3, 1, 1)

    def forward(self, x):
        """
        Forward pass of the neural network.

        Args:
            x (torch.Tensor): mel-spectrogram.

        Returns:
            torch.Tensor: logits (unnormalized scores for each class)

        """
        return self.model(x)


class SpectroSqueezeNet(nn.Module):
    """
    Implements SqueezeNet to classify vehicles based on mel-spectrograms.     

    Reference:
        https://pytorch.org/hub/pytorch_vision_squeezenet/

    Attributes:
        num_classes (int, optional): number of vehicle classes. Defaults to 4.



    """

    def __init__(self, num_classes=4):
        """
        Initializes the neural network layers.

        Args:
            num_classes (int, optional): number of vehicle classes. Defaults to 4.

        Returns:
            None.

        """
        super(SpectroSqueezeNet, self).__init__()

        self.model = models.squeezenet1_1(weights=None,
                                          num_classes=num_classes)

        # adjust the first layer to work with 1-channel spectrograms
        self.model.features[0] = nn.Conv2d(1, 64, 3, 2)

    def forward(self, x):
        """
        Forward pass of the neural network.

        Args:
            x (torch.Tensor): mel-spectrogram.

        Returns:
            torch.Tensor: logits (unnormalized scores for each class)

        """
        return self.model(x)


class RB1(nn.Module):
    """
    Implements a residual block type RB1 for the ResNet-RN1 archietcture.     

    Reference:
        https://eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529390.pdf

    Implementation 

    Attributes:
        in_channels (int): number of input channels.
        num_features (int): number of output features.

    """

    def __init__(self, in_channels, num_features):
        """
        Initializes the neural network layers.

        Args:
            in_channels (int): number of input channels.
            num_features (int): number of output features.

        Returns:
            None.

        """
        super(RB1, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0)

        self.shortcut_downsampling = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=1,
                      stride=2, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )

    def forward(self, x):
        conv_out = self.conv2(self.conv1(x))
        identity = self.shortcut_downsampling(x)

        out = self.maxpool(self.relu(conv_out + identity))
        return out


class RB2(nn.Module):
    """
    Implements a residual block type RB2 for the ResNet-RN1 archietcture.     

    Reference:
        https://eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529390.pdf

    Implementation 

    Attributes:
        in_channels (int): number of input channels.
        num_features (int): number of output features.

    """

    def __init__(self, in_channels, num_features):
        """
        Initializes the neural network layers.

        Args:
            in_channels (int): number of input channels.
            num_features (int): number of output features.

        Returns:
            None.

        """
        super(RB2, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0)

        self.shortcut_downsampling = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=1,
                      stride=2, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )

    def forward(self, x):
        conv_out = self.conv2(self.conv1(x))
        identity = self.shortcut_downsampling(x)

        out = self.maxpool(self.relu(conv_out + identity))
        return out


class RB3(nn.Module):
    """
    Implements a residual block type RB3 for the ResNet-RN1 archietcture.     

    Reference:
        https://eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529390.pdf

    Implementation 

    Attributes:
        in_channels (int): number of input channels.
        num_features (int): number of output features.

    """

    def __init__(self, in_channels, num_features):
        """
        Initializes the neural network layers.

        Args:
            in_channels (int): number of input channels.
            num_features (int): number of output features.

        Returns:
            None.

        """
        super(RB3, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )
        self.relu = nn.ReLU(inplace=True)

        self.shortcut_downsampling = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=1,
                      stride=2, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )

    def forward(self, x):
        conv_out = self.conv2(self.conv1(x))
        identity = self.shortcut_downsampling(x)

        out = self.relu(conv_out + identity)
        return out


class RB9(nn.Module):
    """
    Implements a residual block type RB9 for the ResNet-RN1 archietcture.     

    Reference:
        https://eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529390.pdf

    Implementation 

    Attributes:
        in_channels (int): number of input channels.
        num_features (int): number of output features.

    """

    def __init__(self, in_channels, num_features):
        """
        Initializes the neural network layers.

        Args:
            in_channels (int): number of input channels.
            num_features (int): number of output features.

        Returns:
            None.

        """
        super(RB9, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )
        self.relu = nn.ReLU(inplace=True)

        self.shortcut_downsampling = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=1,
                      stride=2, padding=0, bias=False),
            nn.BatchNorm2d(num_features, eps=0.001)
        )

    def forward(self, x):
        conv_out = self.conv2(self.conv1(x))
        identity = self.shortcut_downsampling(x)

        out = self.relu(conv_out + identity)
        return out


class SpectroResNetRN1(nn.Module):
    """
    Implements ResNet-RN1 to classify vehicles based on mel-spectrograms.     

    Reference:
        https://eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529390.pdf

    Attributes:
        num_classes (int, optional): number of vehicle classes. Defaults to 4.

    """

    def __init__(self, num_classes=4):
        """
        Initializes the neural network layers.

        Args:
            num_classes (int, optional): number of vehicle classes. Defaults to 4.

        Returns:
            None.

        """
        super(SpectroResNetRN1, self).__init__()

        conv1 = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=5, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128, eps=0.001),
            nn.ReLU(inplace=True)
        )

        # Residual block 1
        rb1 = RB1(128, 128)
        # Residual block 2
        rb2 = RB2(128, 128)
        # Residual block 3
        rb3 = RB3(128, 256)
        # Residual block 5  (has the same structure as block 2)
        rb5 = RB2(256, 512)
        # Residual block 9
        rb9 = RB9(512, 512)

        self.conv_backbone = nn.Sequential(*[conv1, rb1, rb2, rb3, rb5, rb9])

        # Global Average Pooling converts feature maps to a vector
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        Forward pass of the neural network.

        Args:
            x (torch.Tensor): mel-spectrogram.

        Returns:
            logits (torch.Tensor): logits (unnormalized scores for each class).

        """
        conv_out = self.conv_backbone(x)
        conv_out = self.avg_pool(conv_out)

        #  Flatten the conv feature before passing it to the classifier
        logits = self.classifier(
            conv_out.view(conv_out.shape[0], -1))
        return logits
