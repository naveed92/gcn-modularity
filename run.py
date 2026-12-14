"""Adapted from: https://github.com/tkipf/pygcn/blob/master/pygcn/train.py"""

import argparse
import torch
import numpy as np
from src.utils import preprocess_adj, preprocess_features, sparse_mx_to_torch_sparse_tensor, load_data, accuracy, \
    chebyshev_polynomials, split_data
import torch.nn.functional as F
import time
from src.models import GCN, GCNMod, GCNAux
from torch import optim

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='cora',
                    help='Specify dataset from values: cora, citeseer, pubmed')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--fastmode', action='store_true', default=False,
                    help='Validate during training pass.')
parser.add_argument('--seed', type=int, default=42, help='Random seed.')
parser.add_argument('--epochs', type=int, default=200,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=16,
                    help='Number of hidden units.')
parser.add_argument('--dropout', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')
parser.add_argument('--encoder', type=str, default='gcn', choices=['gcn', 'cheb'],
                    help='Graph convolution to use: gcn or cheb (ChebNet)')
parser.add_argument('--cheb_order', type=int, default=2,
                    help='Order of the Chebyshev polynomials, for --encoder cheb')
parser.add_argument('--n_label_per_class', type=int, nargs='+', default=[20],
                    help='Number of training labels per class. Several values run one after the other')
parser.add_argument('--weight', type=float, default=0.0,
                    help='Weight of modularity loss (alpha in the paper)')
parser.add_argument('--aux', action='store_true', default=False,
                    help='Compute the modularity loss on an auxiliary layer instead of the output layer')
parser.add_argument('--runs', type=int, default=1,
                    help='Number of runs to average, each with a new random split')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device('cuda' if args.cuda else 'cpu')

np.random.seed(args.seed)
torch.manual_seed(args.seed)

# Load data
adj, features, labels, _, _, _ = load_data(args.dataset)

features = sparse_mx_to_torch_sparse_tensor(preprocess_features(features)).coalesce().to(device)
n_class = labels.shape[1]
labels = torch.LongTensor([np.where(l)[0][0] if sum(l) > 0 else -1 for l in labels.toarray()])

if args.encoder == 'cheb':
    support = [sparse_mx_to_torch_sparse_tensor(t).to(device) for t in chebyshev_polynomials(adj, args.cheb_order)]
else:
    support = sparse_mx_to_torch_sparse_tensor(preprocess_adj(adj)).to(device)


def build_model():
    params = dict(nfeat=features.shape[1], nhid=args.hidden, nclass=n_class, dropout=args.dropout,
                  cheb_order=args.cheb_order if args.encoder == 'cheb' else None)
    if args.weight == 0.0:
        return GCN(**params)
    return (GCNAux if args.aux else GCNMod)(adj=adj, weight=args.weight, **params)


def train(model, optimizer, epoch, y, idx_train, idx_val):
    t = time.time()
    model.train()
    optimizer.zero_grad()
    loss_train = model.loss(features, support, y, idx_train)
    loss_train.backward()
    optimizer.step()

    if args.fastmode or args.runs > 1:
        return

    # Evaluate separately, deactivates dropout
    model.eval()
    with torch.no_grad():
        output = model(features, support)
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.item()),
          'acc_train: {:.4f}'.format(accuracy(output[idx_train], y[idx_train]).item()),
          'loss_val: {:.4f}'.format(F.nll_loss(output[idx_val], y[idx_val]).item()),
          'acc_val: {:.4f}'.format(accuracy(output[idx_val], y[idx_val]).item()),
          'time: {:.4f}s'.format(time.time() - t))


def run(n_label_per_class):
    """Train on a new random split, return the test accuracy"""
    idx_train, idx_test, idx_val = (idx.to(device) for idx in split_data(labels, n_label_per_class))
    y = labels.to(device)
    model = build_model().to(device)
    optimizer = optim.Adam(model.param_groups(args.weight_decay), lr=args.lr)
    for epoch in range(args.epochs):
        train(model, optimizer, epoch, y, idx_train, idx_val)
    model.eval()
    with torch.no_grad():
        output = model(features, support)
    return accuracy(output[idx_test], y[idx_test]).item()


for n in args.n_label_per_class:
    t_total = time.time()
    accs = [run(n) for _ in range(args.runs)]
    print('{} labels per class: test accuracy {:.4f} +- {:.4f} (standard error, {} runs, {:.1f}s)'.format(
        n, np.mean(accs), np.std(accs) / np.sqrt(len(accs)), len(accs), time.time() - t_total))
