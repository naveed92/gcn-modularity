# Original experiment results

Logs and figures from the original experiments, run in 2017 with the TensorFlow code in [`legacy/`](../legacy).
File names use `gcn` for GCN, `gcn_cheby` for 2nd order ChebNet, `reg` for the modularity term on the output layer
("-mod" in the paper) and `tree` for the auxiliary layer ("-aux"). The "modularity constant" is alpha.

| Folder | Contents | In the paper |
|---|---|---|
| `cora_citeseer/` | Cora and Citeseer, 5 to 20 labels per class, 20 runs, no early stopping, and the ICA baseline | Cora: Table 1 (alpha = 0 and 0.5). Citeseer: left out for space |
| `figures/` | `mod_0`, `mod_1`, `mod_2`: T-SNE embeddings for alpha = 0, 0.5, 1. The others are supplementary | Figure 5 |
| `pubmed/` | Same setup on Pubmed, without the auxiliary layer | No |
| `early_stopping/` | Same as `cora_citeseer/`, with early stopping on a validation set | No |
| `sweeps/` | Alpha from 0 to 1, and training nodes sampled at random, by degree or by centrality | No |
| `scalability/` | Training time per epoch (seconds) on synthetic graphs | No |
| `link_prediction/` | Graph autoencoder with a modularity term. ROC AUC, average precision and their standard errors | No |

Except in `sweeps/` and `link_prediction/`, the four numbers on each "Optimization finished" line are accuracy, macro F1
and their standard errors.

## Citeseer accuracy

| Model | 5 | 8 | 11 | 14 | 17 | 20 |
|---|---|---|---|---|---|---|
| ICA | 0.492 ± 0.006 | 0.563 ± 0.007 | 0.591 ± 0.008 | 0.614 ± 0.005 | 0.619 ± 0.006 | 0.630 ± 0.005 |
| GCN | 0.540 ± 0.012 | 0.606 ± 0.011 | 0.639 ± 0.007 | 0.658 ± 0.005 | 0.667 ± 0.005 | 0.678 ± 0.005 |
| ChebNet | 0.550 ± 0.011 | 0.630 ± 0.007 | 0.646 ± 0.007 | 0.669 ± 0.005 | 0.668 ± 0.005 | 0.679 ± 0.003 |
| GCN-mod | 0.579 ± 0.011 | 0.588 ± 0.008 | 0.640 ± 0.009 | 0.673 ± 0.007 | 0.668 ± 0.008 | 0.684 ± 0.006 |
| ChebNet-mod | 0.590 ± 0.016 | 0.636 ± 0.016 | 0.667 ± 0.012 | 0.704 ± 0.006 | 0.694 ± 0.007 | 0.709 ± 0.003 |
| GCN-aux | 0.561 ± 0.013 | 0.580 ± 0.014 | 0.630 ± 0.006 | 0.670 ± 0.006 | 0.665 ± 0.006 | 0.665 ± 0.007 |
| ChebNet-aux | 0.563 ± 0.012 | 0.634 ± 0.007 | 0.655 ± 0.006 | 0.670 ± 0.006 | 0.684 ± 0.005 | 0.688 ± 0.004 |

## Unpublished results in short

These were not peer reviewed.

- **Pubmed:** with alpha = 0.5 and 5 labels per class, accuracy goes from 0.610 to 0.642 for ChebNet, but from 0.686
  to 0.680 for GCN. GCN is also worse with the term at every other label count.
- **Scalability:** the modularity matrix is dense, so the cost grows with the square of the number of nodes. At 8,000
  nodes an epoch takes about 0.33 s, against 0.08 s without the term.
- **Link prediction:** little or no clear gain from the modularity term.
