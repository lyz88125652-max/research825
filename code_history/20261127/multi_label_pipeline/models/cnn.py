def build_network():
    from torch import nn
    return nn.Sequential(nn.Conv1d(1,32,7,padding=3),nn.GELU(),nn.MaxPool1d(4),
        nn.Conv1d(32,64,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(16),nn.Flatten(),
        nn.Linear(1024,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,3))
