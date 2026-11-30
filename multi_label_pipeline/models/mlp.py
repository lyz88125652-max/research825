def build_network(p):
    from torch import nn
    layers=[nn.Flatten()];dims=p['dimensions']
    for j,(a,b) in enumerate(zip(dims,dims[1:])):
        layers.append(nn.Linear(a,b,bias=p['bias']))
        if j<len(dims)-2:
            layers.extend([nn.GELU(approximate=p['gelu_approximate']),nn.Dropout(p['dropout'])])
    return nn.Sequential(*layers)
