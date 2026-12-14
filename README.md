Pytorch Implementation of the CompleNet 2018 paper "[Modularity Optimization as a Training Criterion for Graph Neural Networks](papers/Modularity%20optimization%20as%20a%20training%20criterion%20for%20graph%20neural%20networks.pdf)".

#### Installation:

The pinned versions need Python 3.8, 3.9 or 3.10.

```
pip install -r requirements.txt
```

#### Usage: 

```
python run.py --encoder cheb --weight 0.5 --n_label_per_class 5
```
#### Parameters:
```
--dataset 
Specify dataset to use. Possible values are 'cora', 'citeseer' or 'pubmed'

--encoder
Graph convolution to use. Possible values are 'gcn' or 'cheb' (ChebNet, 2nd order unless --cheb_order is set)

--weight
Specify weight value of community structure preserving term (alpha in the paper), valid values from 0.0 to 1.0

--aux
Compute the community structure preserving term on an auxiliary layer instead of the output layer

--n_label_per_class
Set number of labels per class to sample for training set. Several values run one after the other

--runs
Number of runs to average, each with a new random train/test split
```

#### Results

Each neural model in Table 1 of the paper (accuracy on Cora) is one command, for example for Chebnet-mod. The ICA baseline
is only available as the original code in [`legacy/`](legacy).

```
python run.py --encoder cheb --weight 0.5 --epochs 100 --runs 20 --n_label_per_class 5 8 11 14 17 20
```

The paper's experiments were run with TensorFlow. This is what the PyTorch code in this repository gives for the same setup:

| Model | Options | 5 | 8 | 11 | 14 | 17 | 20 |
|---|---|---|---|---|---|---|---|
| GCN | (none) | 0.664 ± 0.013 | 0.712 ± 0.007 | 0.739 ± 0.006 | 0.779 ± 0.005 | 0.762 ± 0.011 | 0.785 ± 0.005 |
| ChebNet | `--encoder cheb` | 0.599 ± 0.012 | 0.703 ± 0.008 | 0.723 ± 0.005 | 0.760 ± 0.006 | 0.762 ± 0.005 | 0.779 ± 0.004 |
| GCN-mod | `--weight 0.5` | 0.688 ± 0.013 | 0.729 ± 0.008 | 0.749 ± 0.008 | 0.784 ± 0.007 | 0.762 ± 0.014 | 0.780 ± 0.011 |
| Chebnet-mod | `--encoder cheb --weight 0.5` | 0.619 ± 0.022 | 0.766 ± 0.007 | 0.767 ± 0.008 | 0.800 ± 0.005 | 0.802 ± 0.006 | 0.815 ± 0.003 |
| GCN-aux | `--weight 0.5 --aux` | 0.652 ± 0.012 | 0.704 ± 0.011 | 0.734 ± 0.006 | 0.765 ± 0.006 | 0.771 ± 0.005 | 0.773 ± 0.009 |
| Chebnet-aux | `--encoder cheb --weight 0.5 --aux` | 0.632 ± 0.014 | 0.707 ± 0.006 | 0.719 ± 0.007 | 0.763 ± 0.005 | 0.772 ± 0.004 | 0.779 ± 0.004 |

#### Other contents

- [`results/`](results): logs of the original experiments, including Citeseer and Pubmed results that are not in the paper
- [`legacy/`](legacy): the original TensorFlow code and the ICA baseline
- [`supplementary/`](supplementary): related experiments that were not published

#### Citation

```
@inproceedings{murata2018modularity,
  title     = {Modularity Optimization as a Training Criterion for Graph Neural Networks},
  author    = {Murata, Tsuyoshi and Afzal, Naveed},
  booktitle = {Complex Networks IX},
  series    = {Springer Proceedings in Complexity},
  publisher = {Springer International Publishing},
  pages     = {123--135},
  year      = {2018},
  doi       = {10.1007/978-3-319-73198-8_11}
}
```
