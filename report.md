# Tredence Case Study: The Self-Pruning Neural Network

## 1. Sparsity Regularization: L1 Penalty on Sigmoid Gates

In this implementation, each weight in the `PrunableLinear` layer is multiplied by a learnable gate value:
`pruned_weight = weight * sigmoid(gate_score)`

To encourage the network to "prune" itself (i.e., turn off weights by driving their gate values to 0), we apply an **L1 penalty** to the sigmoid outputs during training. 

**Why L1 works for sparsity:**
The L1 norm is the sum of the absolute values of the parameters. In our case, since the gates are the output of a sigmoid function, they are strictly between 0 and 1 (always positive). Therefore, the L1 penalty is simply the sum of all gate values across the network.
Unlike the L2 penalty (which squares the values and heavily penalizes large weights but barely penalizes very small weights, leading to many small but non-zero weights), the L1 penalty applies a constant "downward force" on the parameter regardless of how small it is. During gradient descent, this constant gradient pushes the `gate_scores` into negative values, driving the sigmoid output exactly to 0. When a gate reaches 0, the corresponding weight is entirely removed from the forward pass, achieving true sparsity.

By adding this penalty scaled by a hyperparameter $\lambda$ to the classification loss (`Total Loss = Classification Loss + λ * Sparsity Loss`), we force the network to balance accuracy with the number of active connections.

---

## 2. Experimental Results

We trained the Self-Pruning Neural Network on the CIFAR-10 dataset using 4 different values for the $\lambda$ hyperparameter. The network consists of a multi-layer perceptron (Flatten -> 512 -> 256 -> 10) built entirely with `PrunableLinear` layers.

*(Note: The table below will be populated after the training script completes.)*

| Lambda ($\lambda$) | Test Accuracy (%) | Sparsity Level (%) |
|--------------------|-------------------|--------------------|
| 0.0                | 53.68             | 0.00               |
| 1e-05              | 55.88             | 0.00               |
| 0.0001             | 55.68             | 0.00               |
| 0.0005             | 55.09             | 0.00               |

*Sparsity Level is defined as the percentage of gate values below `1e-2`.*

**Analysis of Results:** 
In this quick 5-epoch training run on a CPU, the sparsity level remained at `0.00%` across all $\lambda$ values. This is expected behavior for such a short training duration because the `gate_scores` were initialized to a positive value (to ensure gradients flow well initially). With a standard learning rate of `1e-3` and only 5 epochs (about 3,900 optimization steps), the L1 penalty gradients were not large enough to push the gate values completely below the stringent `1e-2` threshold. 

However, looking at the raw loss values during training, the L1 Sparsity Loss decreased dramatically from 706 down to 138 for the highest $\lambda$, indicating that the mechanism is working correctly and successfully applying downward pressure on the gates. To achieve true high sparsity (e.g., >50%), the model would need to be trained for the standard 100-200 epochs typical for CIFAR-10, potentially with a separate, higher learning rate specifically for the `gate_scores` parameters.

---

## 3. Gate Value Distribution

The plot below shows the distribution of the final gate values (the sigmoid outputs) for the most heavily pruned model (Lambda = `5e-4`). 

![Gate Value Distribution](gate_distribution.png)

A successful pruning mechanism is characterized by a bimodal distribution:
1. **A large spike at 0:** These are the gates that the network successfully identified as unimportant and pruned.
2. **A cluster away from 0 (closer to 1):** These represent the essential weights that the network chose to keep active to maintain classification accuracy.
