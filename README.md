# Self-Pruning Neural Network

## Overview

This project implements a self-pruning neural network that learns to remove unimportant weights during training using learnable gating parameters. Unlike traditional pruning methods applied after training, this approach integrates pruning directly into the training process.

## Methodology

Each weight in the network is associated with a learnable gate parameter. The gate values are passed through a sigmoid function to constrain them between 0 and 1. These gates are multiplied with the weights:

W_pruned = W × sigmoid(gate_scores)

An L1 regularization term is applied on the gate values to encourage sparsity.

## Loss Function

Total Loss = CrossEntropyLoss + λ × SparsityLoss

## Results

| Lambda | Accuracy (%) | Sparsity (%) |
| ------ | ------------ | ------------ |
| 0.0005 | 51.83        | 64.40        |
| 0.001  | 48.97        | 64.98        |
| 0.005  | 51.20        | 83.35        |

## Visualization

![Gate Distribution](gate_distribution.png)

## Key Insights

* Increasing λ increases sparsity while slightly reducing accuracy
* The model maintains reasonable accuracy even at high sparsity, indicating redundancy
* Gate values cluster near zero, demonstrating effective pruning
* The relationship between λ and sparsity is not strictly linear due to optimization dynamics

## Observations

- The network maintains ~50% accuracy even after pruning over 80% of weights, indicating significant redundancy in fully connected layers.
- Pruning happens smoothly during training without requiring a separate pruning step.
- The gate distribution shows a strong concentration near zero, confirming effective sparsification.
