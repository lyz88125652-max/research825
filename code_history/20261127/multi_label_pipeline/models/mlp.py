def build_network():
    from torch import nn
    return nn.Sequential(nn.Flatten(),nn.Linear(1280,256),nn.GELU(),nn.Dropout(.3),
        nn.Linear(256,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,3))
