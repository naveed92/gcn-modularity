# Supplementary experiments

Related experiments that are not in the paper and were not peer reviewed. Like [`legacy/`](../legacy), they need
TensorFlow 1 and are kept as a record. Results are in [`results/`](../results).

- `scalability/`: training time on synthetic graphs
- `link_prediction/`: graph autoencoder with a modularity term. `link_pred.py` averages over one train/test split,
  `link_pred_2.py` over different splits. `gae/` is [tkipf/gae](https://github.com/tkipf/gae) with small changes
  (MIT, see `gae/LICENCE`).

The scalability code imports the `gcn` package from `legacy/`. Link prediction loads `data/<dataset>.pkl`, which is not
included; [`legacy/README.md`](../legacy/README.md) says how it was made.
