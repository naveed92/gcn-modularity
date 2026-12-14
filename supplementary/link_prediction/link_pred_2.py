from __future__ import division
from __future__ import print_function

import time
import os
import pickle as pkl

# Train on CPU (hide GPU) due to memory constraints
os.environ['CUDA_VISIBLE_DEVICES'] = ""

import tensorflow as tf
import numpy as np
import scipy.sparse as sp

from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score

from gae.optimizer import OptimizerAE, OptimizerVAE
from gae.model import GCNModelAE, GCNModelVAE
from gae.preprocessing import preprocess_graph, construct_feed_dict, sparse_to_tuple, mask_test_edges
from gae.preprocessing import chebyshev_polynomials
from gae.layers import Dense
from itertools import product
import argparse

# Set Tensorflow Flags

tf.app.flags.FLAGS = tf.flags._FlagValues()
tf.app.flags._global_parser = argparse.ArgumentParser()

# Settings
flags = tf.app.flags
FLAGS = flags.FLAGS
flags.DEFINE_float('learning_rate', 0.01, 'Initial learning rate.')
flags.DEFINE_integer('epochs', 200, 'Number of epochs to train.')
flags.DEFINE_integer('hidden1', 32, 'Number of units in hidden layer 1.')
flags.DEFINE_integer('hidden2', 16, 'Number of units in hidden layer 2.')
flags.DEFINE_float('weight_decay', 0., 'Weight for L2 loss on embedding matrix.')
flags.DEFINE_float('dropout', 0., 'Dropout rate (1 - keep probability).')
flags.DEFINE_string('model', 'gcn_ae', 'Model string.')
flags.DEFINE_integer('features', 1, 'Whether to use features (1) or not (0).')

model_str = FLAGS.model


# In[7]:

#dataset = 'citeseer' # cora, citeseer or pubmed
encoder = 'gcn' # gcn', 'gcn_cheby', 'dense'
model_degree = 2
tree_decoder = True
show_epochs = True
#modularity = 0
#test_percent = 10
val_percent = 20
num_epochs = 200
early_stopping = 10


# Experiment settings to iterate over
mod_vals = [0.0, 0.1, 0.5]
test_percents = [10, 30, 50, 70]
datasets = ['cora', 'citeseer']

avg_runs = 10

# Clear all files
for dataset in datasets:
    with open("results_" + str(dataset) + "_link" + ".txt", 'w') as file:
        file.write("")

# List holding final results
result_dict = []

# Main Loop
for setting in product(datasets, test_percents, mod_vals):
    dataset = setting[0]
    test_percent = setting[1]
    modularity = setting[2]
    
    filename = "results_" + str(dataset) + "_link"
    
    stdout = ("Running for " + str(dataset) +" with "+str(test_percent)+" random test examples and modularity value " + str(modularity))
    with open(filename + ".txt", 'a') as file:
        file.write(stdout + "\n")
    print(stdout)
    
    # Load data
    adj_, features, y_train, y_val, y_test, train_mask, val_mask, test_mask = tuple(pkl.load(open('data/' + dataset + ".pkl", "rb")))
    # Store original adjacency matrix (without diagonal entries) for later
    adj_orig = adj_
    adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
    adj_orig.eliminate_zeros()
    
    if FLAGS.features == 0:
        features = sp.identity(features.shape[0])  # featureless

    num_nodes = adj_.shape[0]
    features = sparse_to_tuple(features.tocoo())
    num_features = features[2][1]
    features_nonzero = features[1].shape[0]
    
    avg_results = []
    for run in range(avg_runs):
    
        stdout = ("Run "+str(run)+" for step "+str(modularity)+" and "+str(test_percent)+" percent test examples.")
        with open(filename + ".txt", 'a') as file:
            file.write(stdout + "\n")
        print(stdout)
        
#       -----------------------------------------------------------------------------------        

        adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false =                                                  mask_test_edges(adj_, test_percent, val_percent)
        adj = adj_train
        A = adj.toarray()
        D = sum(A)
        e = np.sum(A) / 2
        n = A.shape[1]
        B = A  - np.outer(D,D)/(2*e)
        A = None

        if encoder=='gcn_cheby':
            support = chebyshev_polynomials(adj, model_degree)
            num_supports=model_degree+1
        if encoder=='gcn':
            support = [preprocess_graph(adj)]
            num_supports = 1
            
#       ----------------------------------------------------------------------------------- 

        tf.reset_default_graph()

        placeholders = {
            'support': [tf.sparse_placeholder(tf.float32) for _ in range(num_supports)],
            'features': tf.sparse_placeholder(tf.float32),
            'num_features_nonzero': tf.placeholder(tf.int32), # helper variable for sparse dropout
            'adj_orig': tf.sparse_placeholder(tf.float32),
            'dropout': tf.placeholder_with_default(0., shape=())
        }

        # Create model
        model = None
        if model_str == 'gcn_ae':
            model = GCNModelAE(placeholders, num_features, features_nonzero)
        elif model_str == 'gcn_vae':
            model = GCNModelVAE(placeholders, num_features, num_nodes, features_nonzero)

        pos_weight = float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()
        norm = adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2)

        # Optimizer
        with tf.name_scope('optimizer'):
            if model_str == 'gcn_ae':
                opt = OptimizerAE(preds=model.reconstructions,
                                    labels=tf.reshape(tf.sparse_tensor_to_dense(placeholders['adj_orig'],
                                    validate_indices=False), [-1]),
                                    pos_weight=pos_weight,
                                    norm=norm)

                ################################################################################

                opt.cost += (1 - modularity) * opt.norm * tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(
                        logits=opt.preds_sub, targets=opt.labels_sub, pos_weight=opt.pos_weight))

                if not tree_decoder:
                    opt.cost -= modularity * tf.trace(tf.matmul(tf.matmul(tf.transpose(tf.nn.softmax(
                                    model.embeddings)),tf.cast((B), tf.float32)), tf.nn.softmax
                                                              (model.embeddings))) * (1/(2*e))
                else:
                    aux_layer = Dense(FLAGS.hidden1, y_test.shape[1], placeholders=placeholders)
                    aux_act = aux_layer(model.hidden1)
                    opt.cost -= modularity * tf.trace(tf.matmul(tf.matmul(tf.transpose(tf.nn.softmax(
                                        aux_act)),tf.cast((B), tf.float32)), tf.nn.softmax(
                                                                aux_act))) * (1/(2*e))
        #            for var in aux_layer.vars.values():
        #                model.loss += FLAGS.weight_decay * tf.nn.l2_loss(var)  


                opt.opt_op = opt.optimizer.minimize(opt.cost)

                ################################################################################

            elif model_str == 'gcn_vae':
                opt = OptimizerVAE(preds=model.reconstructions, 
                                   labels=tf.reshape(tf.sparse_tensor_to_dense(placeholders['adj_orig'],
                                    validate_indices=False), [-1]),
                                   model=model, num_nodes=num_nodes,
                                   pos_weight=pos_weight,
                                   norm=norm)

        # Initialize session
        sess = tf.Session()
        sess.run(tf.global_variables_initializer())

        cost_val = []
        acc_val = []

        def get_roc_score(edges_pos, edges_neg, emb=None):
            if emb is None:
                feed_dict.update({placeholders['dropout']: 0})
                emb = sess.run(model.z_mean, feed_dict=feed_dict)

            def sigmoid(x):
                return 1 / (1 + np.exp(-x))

            # Predict on test set of edges
            adj_rec = np.dot(emb, emb.T)
            preds = []
            pos = []
            for e in edges_pos:
                preds.append(sigmoid(adj_rec[e[0], e[1]]))
                pos.append(adj_orig[e[0], e[1]])

            preds_neg = []
            neg = []
            for e in edges_neg:
                preds_neg.append(sigmoid(adj_rec[e[0], e[1]]))
                neg.append(adj_orig[e[0], e[1]])

            preds_all = np.hstack([preds, preds_neg])
            labels_all = np.hstack([np.ones(len(preds)), np.zeros(len(preds))])
            roc_score = roc_auc_score(labels_all, preds_all)
            ap_score = average_precision_score(labels_all, preds_all)

            return roc_score, ap_score


        cost_val = []
        acc_val = []
        val_roc_score = []

        adj_label = adj_train + sp.eye(adj_train.shape[0])
        adj_label = sparse_to_tuple(adj_label)

        # Train model
        for epoch in range(FLAGS.epochs):
            t = time.time()
            # Construct feed dictionary
            feed_dict = construct_feed_dict(features, support, adj_label, placeholders)
            feed_dict.update({placeholders['dropout']: FLAGS.dropout})
            # Run single weight update
            outs = sess.run([opt.opt_op, opt.cost, opt.accuracy], feed_dict=feed_dict)
            # Compute average loss
            avg_cost = outs[1]
            avg_accuracy = outs[2]
            roc_curr, ap_curr = get_roc_score(val_edges, val_edges_false)
            val_roc_score.append(roc_curr)
            if show_epochs:
                print("Epoch:", '%04d' % (epoch + 1), "train_loss=", "{:.5f}".format(avg_cost),
                      "train_acc=", "{:.5f}".format(avg_accuracy), "val_roc=", "{:.5f}".format(val_roc_score[-1]),
                      "val_ap=", "{:.5f}".format(ap_curr),
                      "time=", "{:.5f}".format(time.time() - t))
            if epoch > early_stopping and val_roc_score[-1] < np.mean(val_roc_score[-(early_stopping+1):-1]):
                print("Early stopping at epoch " + str(epoch))
                break
        print("Optimization Finished!")

        roc_score, ap_score = get_roc_score(test_edges, test_edges_false)
        #print('Test ROC score: ' + str(roc_score))
        #print('Test AP score: ' + str(ap_score))
        #-----------------------------------------------------------------------------------
        
        avg_results.append([roc_score, ap_score])
        
    result = np.average(avg_results, axis=0)
    result = np.append(result,(np.std(avg_results, axis=0)/np.sqrt(avg_runs)))
    
    stdout=("Optimization finished for "+str(test_percent)+" percent test examples and modularity constant "+str(modularity)+" with results "+str(result))
    with open(filename + ".txt", 'a') as file:
        file.write(stdout + "\n")
    print(stdout)

    # Store results of this loop
    result_dict.append({
            'dataset': str(dataset),
            'modularity': str(modularity),
            'test_percent': str(test_percent),
            'result': result
        })
    
# Save final file
with open("link_pred_results.pkl", 'wb') as f:
    pkl.dump(result_dict, f)

