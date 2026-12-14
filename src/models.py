"""Adapted From: https://github.com/tkipf/pygcn/blob/master/pygcn/models.py"""

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layers import GraphConvolution, ChebConvolution


class GCN(nn.Module):
    """Two-layer graph convolutional network. cheb_order=None gives Kipf's GCN, an integer K gives a K-th order ChebNet"""

    def __init__(self, nfeat, nhid, nclass, dropout, cheb_order=None):
        super().__init__()
        if cheb_order is None:
            self.gc1 = GraphConvolution(nfeat, nhid)
            self.gc2 = GraphConvolution(nhid, nclass)
        else:
            self.gc1 = ChebConvolution(nfeat, nhid, cheb_order)
            self.gc2 = ChebConvolution(nhid, nclass, cheb_order)
        self.dropout = dropout

    def param_groups(self, weight_decay):
        """Weight decay on the first layer only, as in the experiments in the paper"""
        return [{'params': list(self.gc1.parameters()), 'weight_decay': weight_decay},
                {'params': list(self.gc2.parameters()), 'weight_decay': 0.}]

    def hidden(self, x, adj):
        # x is sparse: only its non-zero values need dropout
        x = torch.sparse_coo_tensor(x.indices(), F.dropout(x.values(), self.dropout, training=self.training), x.shape)
        return F.relu(self.gc1(x, adj))

    def output(self, h, adj):
        h = F.dropout(h, self.dropout, training=self.training)
        return F.log_softmax(self.gc2(h, adj), dim=1)

    def forward(self, x, adj):
        return self.output(self.hidden(x, adj), adj)

    def loss(self, x, adj, y, loss_idx):
        return F.nll_loss(self.forward(x, adj)[loss_idx], y[loss_idx])


class GCNMod(GCN):
    """GCN or ChebNet with a modularity term on the output layer, to incorporate network community structure"""

    def __init__(self, nfeat, nhid, nclass, dropout, adj, weight=0.5, cheb_order=None):
        super().__init__(nfeat, nhid, nclass, dropout, cheb_order)
        self.weight = weight

        A = adj.toarray()
        D = sum(A)
        self.e = np.sum(A) / 2
        B = A - np.outer(D, D) / (2 * self.e)
        self.register_buffer('B', torch.FloatTensor(B), persistent=False)

    def modularity(self, H):
        """Q = tr(H^T B H) / 2e for a soft community assignment H"""
        return torch.sum(H * torch.matmul(self.B, H)) / (2 * self.e)

    def loss(self, x, adj, y, loss_idx):
        output = self.forward(x, adj)
        loss_sup = F.nll_loss(output[loss_idx], y[loss_idx])
        return (1 - self.weight) * loss_sup - self.weight * self.modularity(output.exp())


class GCNAux(GCNMod):
    """GCNMod with the modularity term on a separate feed-forward layer, which shares the first graph convolution"""

    def __init__(self, nfeat, nhid, nclass, dropout, adj, weight=0.5, cheb_order=None):
        super().__init__(nfeat, nhid, nclass, dropout, adj, weight, cheb_order)
        self.aux = nn.Linear(nhid, nclass, bias=False)
        nn.init.xavier_uniform_(self.aux.weight)

    def param_groups(self, weight_decay):
        return super().param_groups(weight_decay) + [{'params': list(self.aux.parameters()), 'weight_decay': weight_decay}]

    def loss(self, x, adj, y, loss_idx):
        h = self.hidden(x, adj)
        loss_sup = F.nll_loss(self.output(h, adj)[loss_idx], y[loss_idx])
        h_aux = F.softmax(F.relu(self.aux(h)), dim=1)
        return (1 - self.weight) * loss_sup - self.weight * self.modularity(h_aux)
