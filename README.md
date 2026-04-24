# The Self-Pruning Neural Network (Tredence Case Study)

This repository contains my solution for the Tredence AI Engineering Intern Case Study. The goal of this project is to design and implement a neural network in PyTorch that learns to dynamically prune its own connections during the training process using a custom L1 sparsity penalty.

## Repository Contents

* `self_pruning_network.py`: The main Python script containing the custom `PrunableLinear` layer, the neural network architecture, and the complete training and evaluation loop.
* `report.md`: A detailed report explaining the math behind the L1 penalty on the sigmoid gates, the experimental results across different $\lambda$ (sparsity) values, and a performance analysis.
* `gate_distribution.png`: A histogram plot showing the distribution of the final gate values, demonstrating the pruning mechanism in action.
* `requirements.txt`: The Python dependencies required to run the code.

## How to Run

1. Clone this repository to your local machine.
2. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute the training script:
   ```bash
   python self_pruning_network.py
   ```
   
The script will automatically download the CIFAR-10 dataset (if not present), train the model across 4 different $\lambda$ values for 5 epochs each, print a markdown table of the test accuracies and sparsity levels, and save the final gate value distribution plot to the disk.
