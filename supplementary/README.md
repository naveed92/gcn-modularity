# Supplementary experiments

Related experiments that are not in the paper and were not peer reviewed. Like [`legacy/`](../legacy), they need
TensorFlow 1 and are kept as a record. Results are in [`results/`](../results).

- `polblogs/`: community detection on the political blogs network with the modularity term only (alpha = 1) and no
  labels. The saved run has a mean accuracy of 0.684 ± 0.025 over 20 runs, from 0.52 to 0.95. The notebook also holds
  typed-in scores of about 0.95 for both the GCN and an NMF baseline; the settings behind those GCN scores are not recorded.
  Data by L. Adamic and N. Glance, see `polblogs_source.txt`.
- `scalability/`: training time on synthetic graphs. Uses `legacy/gcn`.
- `link_prediction/`: graph autoencoder with a modularity term. `link_pred.py` averages over one train/test split,
  `link_pred_2.py` over different splits. `gae/` is [tkipf/gae](https://github.com/tkipf/gae) with small changes
  (MIT, see `gae/LICENCE`).

The polblogs and scalability code imports the `gcn` package from `legacy/`.
