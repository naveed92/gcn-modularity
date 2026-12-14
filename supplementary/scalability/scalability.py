import pickle as pkl
import scipy.sparse as sp
import numpy as np
import networkx as nx
import tensorflow as tf
import time
from sklearn import metrics
from gcn.utils import *
from gcn.models import GCN, MLP
from gcn.layers import Dense
from gcn.metrics import *


sampling = 'random' # random, degree or centrality
encoder = 'gcn' # gcn', 'gcn_cheby', 'dense'
decoder = 'reg' # tree or reg
model_degree = 5
early_stopping = True
show_epochs = True
avg_runs = 1
steps = [0.5]
examples = [10]
epoch_count = 30
#filename = "results_" + str(dataset) + "_" + str(encoder) + "_" + str(decoder)
#avg_runs = 20
#steps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
#examples = [1, 2, 3, 5, 8, 10, 15, 20]


# In[67]:

# Set Tensorflow Flags
import argparse
tf.app.flags.FLAGS = tf.flags._FlagValues()
tf.app.flags._global_parser = argparse.ArgumentParser()

# Settings
flags = tf.app.flags
FLAGS = flags.FLAGS
flags.DEFINE_string('model', encoder, 'Model string.')  # 'gcn', 'gcn_cheby', 'dense'
flags.DEFINE_float('learning_rate', 0.01, 'Initial learning rate.')
flags.DEFINE_integer('epochs', epoch_count, 'Number of epochs to train.')
flags.DEFINE_integer('hidden1', 16, 'Number of units in hidden layer 1.')
flags.DEFINE_float('dropout', 0.5, 'Dropout rate (1 - keep probability).')
flags.DEFINE_float('weight_decay', 5e-4, 'Weight for L2 loss on embedding matrix.')
flags.DEFINE_integer('early_stopping', 10, 'Tolerance for early stopping (# of epochs).')
flags.DEFINE_integer('max_degree', model_degree, 'Maximum Chebyshev polynomial degree.')

# Set random seed
seed = 123
np.random.seed(seed)
tf.set_random_seed(seed)

# Create stochastic blockmodel

color_list = ['#ff0000','#00ff00','#0000ff','#ffff00','#00ffff','#ff00ff','#808000','#800080','#ffa500','#ff1493']
n_class = 2
nodes_per_group = 2500

#graph = nx.planted_partition_graph(n_class, nodes_per_group, 1 - mixing_parameter, mixing_parameter)
graph = nx.planted_partition_graph(n_class, nodes_per_group, 1 * 1.8/nodes_per_group, 1 * 0.2/nodes_per_group)

adj = nx.adjacency_matrix(graph).astype(np.int64)
n = adj.shape[0]
x = sp.identity(n, format='lil')

node_list = graph.nodes()
community_lists = [node_list[i:i+nodes_per_group] for i in range(0, n, nodes_per_group)]
label_list = [idx for idx, community_list in enumerate(community_lists) for item in community_list]
labels = np.eye(n_class)[label_list]

# Compute Modularity Matrix
A = adj.toarray()
D = sum(A)
e = np.sum(A) / 2
m = x.shape[1]
n_class = labels.shape[1]
B = A  - np.outer(D,D)/(2*e)
A = None

print(str(n)+" nodes and "+str(e)+" edges\n")

# Some preprocessing
features = preprocess_features(x)
if FLAGS.model == 'gcn':
    support = [preprocess_adj(adj)]
    num_supports = 1
    model_func = GCN
elif FLAGS.model == 'gcn_cheby':
    support = chebyshev_polynomials(adj, FLAGS.max_degree)
    num_supports = 1 + FLAGS.max_degree
    model_func = GCN
elif FLAGS.model == 'dense':
    support = [preprocess_adj(adj)]  # Not used
    num_supports = 1
    model_func = MLP
else:
    raise ValueError('Invalid argument for model: ' + str(FLAGS.model))

def evaluate(features, support, labels, mask, placeholders):
    t_test = time.time()
    feed_dict_val = construct_feed_dict(features, support, labels, mask, placeholders)
    feed_dict_val.update({placeholders['modularity']: modularity})
    outs_val = sess.run([model.loss, model.accuracy], feed_dict=feed_dict_val)
    return outs_val[0], outs_val[1], (time.time() - t_test)

def compute_metrics(features, support, y_test, test_mask, placeholders):
    feed_dict = construct_feed_dict(features, support, y_test, test_mask, placeholders)
    preds = sess.run([model.predict()], feed_dict=feed_dict)[0]
    test_preds_labels = np.argmax(preds[test_mask], axis=1)
    y_test_labels = np.argmax(y_test[test_mask], axis=1)
    acc_score = metrics.accuracy_score(y_test_labels, test_preds_labels)
    nmi_score = metrics.normalized_mutual_info_score(y_test_labels, test_preds_labels)
#    f1_score = metrics.f1_score(y_test_labels, test_preds_labels, average='binary')
#    f1_micro = metrics.f1_score(y_test_labels, test_preds_labels, average='binary')
    return [acc_score, nmi_score]

# Set training and test sets
# samples k labels from each class and returns a boolean array
def sample_labels(labels, k, sampling='random'):
    n_class = labels.shape[1]
    mask = np.zeros(labels.shape[0])
    for i in range(n_class):
        ids = np.nonzero(labels[:,i])[0]
        if k > len(ids):
            print("Sample size larger than number of labelled examples for class " + str(i))
            return
        if sampling=='random':
            sampled = np.random.choice(ids, k, replace=False)
            mask[sampled] = 1
        if sampling=='degree':
            sampled = np.argsort(D[ids])[-k:]
            mask[ids[sampled]] = 1
#        if sampling=='centrality':
#            sampled = np.argsort(p_rank[ids])[-k:]
#            mask[ids[sampled]] = 1
    return np.array(mask, dtype=np.bool)

# Split train, test and validation data randomly
def split_data(labels, n_train, n_test=5, n_val=5, sampling='random'):
    n = labels.shape[0]
    label_mask = list(np.sum(labels,axis=1) == 1)
    train_mask = sample_labels(labels, n_train, sampling = sampling)
    test_val_mask = label_mask * np.invert(train_mask)
    test_val_idx = np.nonzero(test_val_mask==True)[0]
    test_idx = np.random.choice(test_val_idx, n_test, replace=False)
    val_idx = list(set(test_val_idx) - set(test_idx))
    val_idx = np.random.choice(val_idx, n_val, replace=False)
    test_mask = sample_mask(test_idx, n)
    val_mask = sample_mask(val_idx, n)
    y_train = (labels.T * train_mask).T
    y_test = (labels.T * test_mask).T
    y_val = (labels.T * val_mask).T
    return train_mask, test_mask, val_mask, y_train, y_test, y_val


np.random.seed(seed)
tf.set_random_seed(seed)

results = []

for step in steps:
    metric_dict = {}
    
    stdout = ("Running for modularity constant value " + str(step))

    print(stdout)
    
    modularity = step
    
    for example in examples:

        stdout = ("Running for " + str(example) + " random training examples")
        print(stdout)
        
        tf.reset_default_graph()
        
        # Averaging for n runs
        avg_results = []
        for run in range(avg_runs):
            stdout = ("Run " + str(run) + " for step " + str(step) + " and " + str(example) + " examples.")
            
            # Set training, test and validation sets
            train_mask, test_mask, val_mask, y_train, y_test, y_val = split_data(labels, example)
            test_mask[:] = True
            y_test = labels
#            train_mask, test_mask, val_mask, y_train, y_test, y_val = split_data_new(labels, 5, 5)

            # Define placeholders
            placeholders = {
                'support': [tf.sparse_placeholder(tf.float32) for _ in range(num_supports)],
                'features': tf.sparse_placeholder(tf.float32, shape=tf.constant(features[2], dtype=tf.int64)),
                'labels': tf.placeholder(tf.float32, shape=(None, y_train.shape[1])),
                'labels_mask': tf.placeholder(tf.int32),
                'dropout': tf.placeholder_with_default(0., shape=()),
                'num_features_nonzero': tf.placeholder(tf.int32), # helper variable for sparse dropout
                'modularity': tf.placeholder_with_default(0., shape=())
            }

#########################################################################################################################
            
            # Create model
            model = model_func(placeholders, features[2][1])
            
            # Cross entropy error
            model.loss += (1 - model.placeholders['modularity']) * masked_softmax_cross_entropy(
                model.outputs, model.placeholders['labels'], model.placeholders['labels_mask'])
            
            # Modularity loss

            if decoder=='reg':
                model.loss -= model.placeholders['modularity'] * tf.trace(tf.matmul(tf.matmul(tf.transpose(
                        tf.nn.softmax(model.outputs)),tf.cast((B), tf.float32)), tf.nn.softmax(model.outputs))) * (1/(2*e))

            if decoder=='tree':
                aux_layer = Dense(FLAGS.hidden1, n_class, placeholders=placeholders)
                aux_act = aux_layer(model.activations[-2])
                model.loss -= model.placeholders['modularity'] * tf.trace(tf.matmul(tf.matmul(tf.transpose(
                        tf.nn.softmax(aux_act)),tf.cast((B), tf.float32)), tf.nn.softmax(aux_act))) * (1/(2*e))
                for var in aux_layer.vars.values():
                    model.loss += FLAGS.weight_decay * tf.nn.l2_loss(var)
            
            model.opt_op = model.optimizer.minimize(model.loss)
                
#########################################################################################################################
            
            # Initialize session
            sess = tf.Session()

            # Init variables
            sess.run(tf.global_variables_initializer())
            cost_val = []

            # Train model
            for epoch in range(FLAGS.epochs):

                t = time.time()
                # Construct feed dictionary
                feed_dict = construct_feed_dict(features, support, y_train, train_mask, placeholders)
                feed_dict.update({placeholders['dropout']: FLAGS.dropout})
                feed_dict.update({placeholders['modularity']: modularity})

                # Training step
                outs = sess.run([model.opt_op, model.loss, model.accuracy], feed_dict=feed_dict)

                if show_epochs:
                    print("time=", "{:.5f}".format(time.time() - t))

            avg_results.append(compute_metrics(features, support, y_test, test_mask, placeholders))
        
        # Average over all 10 runs and add to results dict
        metric_dict[example] = np.average(avg_results, axis=0)
        metric_dict[example] = np.append(metric_dict[example],(np.std(avg_results, axis=0)/np.sqrt(avg_runs)))
        
        stdout=("Optimization finished for "+str(example)+" examples and modularity constant "+str(step)+" with results "+str(metric_dict[example]))
        print(stdout)
        
    results.append(metric_dict)
