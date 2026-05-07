import torch.nn as nn
import torch.nn.functional as F
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(8*8*64, 2048)
        self.fc2 = nn.Linear(2048, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [3,32,32] -> [32,16,16]
        x = self.pool(F.relu(self.conv2(x)))  # [32,16,16] -> [64,8,8]
        x = x.view(-1, 8*8*64)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
