# Original TensorFlow code

The code behind the results in the paper, kept as a record. It needs TensorFlow 1 and Python 3.6 or so and is not
maintained. Use `run.py` in the root of this repository to run the models.

- `mod_gcn.py`: the experiment loop. The settings at the top are those of its last use, on Pubmed.
- `gcn/`: [tkipf/gcn](https://github.com/tkipf/gcn) with small changes (MIT, see `gcn/LICENCE`)
- `ica_experiments.ipynb`, `ica/`: the ICA baseline, from [tkipf/ica](https://github.com/tkipf/ica) (MIT, see `ica/LICENCE`)
- `plotter_new.ipynb`: plots and LaTeX table rows, from `results_final/` and `link_pred_results.pkl`

The scripts load `data/<dataset>.pkl` and `data/<dataset>_labels.pkl`, which are not included. The first is the pickled
output of `load_data()` in `gcn/utils.py`, the second the one-hot label matrix for all nodes.
