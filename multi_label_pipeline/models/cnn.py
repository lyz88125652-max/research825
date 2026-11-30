def build_network(p):
    from torch import nn
    c=p['channels'];layers=[]
    for j,k in enumerate(p['kernels']):
        layers.extend([nn.Conv1d(c[j],c[j+1],kernel_size=k,padding=p['padding'][j],
            stride=p['stride'],dilation=p['dilation'],groups=p['groups'],bias=p['bias'],padding_mode=p['padding_mode']),
            nn.GELU(approximate=p['gelu_approximate'])])
        if j==0: layers.append(nn.MaxPool1d(p['max_pool_kernel'],stride=p['max_pool_stride']))
    layers.extend([nn.AdaptiveAvgPool1d(p['adaptive_pool']),nn.Flatten(),
        nn.Linear(c[-1]*p['adaptive_pool'],p['hidden_dim'],bias=p['bias']),
        nn.GELU(approximate=p['gelu_approximate']),nn.Dropout(p['dropout']),
        nn.Linear(p['hidden_dim'],p['outputs'],bias=p['bias'])])
    return nn.Sequential(*layers)
