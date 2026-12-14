"""Adapted from: https://github.com/tkipf/pygcn/blob/master/pygcn/layers.py

Initialisation and the default of no bias follow the TensorFlow version (https://github.com/tkipf/gcn),
which the experiments in the paper were run with.
"""

import torch
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=False):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class ChebConvolution(Module):
    """
    ChebNet layer (https://arxiv.org/abs/1606.09375): one weight matrix per Chebyshev polynomial,
    T_0 to T_order. Takes the list of polynomials from chebyshev_polynomials() instead of a single matrix.
    """

    def __init__(self, in_features, out_features, order):
        super(ChebConvolution, self).__init__()
        self.convs = torch.nn.ModuleList(
            [GraphConvolution(in_features, out_features) for _ in range(order + 1)])

    def forward(self, input, supports):
        return sum(conv(input, support) for conv, support in zip(self.convs, supports))
