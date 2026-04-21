# Self-Pruning Neural Network in PyTorch

This project implements a self-pruning neural network for CIFAR-10 classification using learnable gates on every weight. The goal is to train a model that can reduce unimportant connections during training while still maintaining useful classification accuracy.

## What This Project Does

- Implements a custom `PrunableLinear` layer from scratch.
- Uses learnable `gate_scores` with `sigmoid` gates for weight pruning.
- Builds a feedforward neural network for CIFAR-10 classification.
- Trains with cross-entropy loss plus an L1 sparsity penalty on gate values.
- Runs experiments with multiple sparsity strengths.
- Reports validation accuracy, test accuracy, and sparsity percentage.
- Saves a histogram of learned gate values for visualization.

## Core Idea

Each layer computes:

```text
gates = sigmoid(gate_scores)
pruned_weights = weight * gates
output = x @ pruned_weights.T + bias
```

The total loss is:

```text
Total Loss = CrossEntropyLoss + lambda * SparsityLoss
```

where `SparsityLoss` is the L1 sum of all gate values.

## Project Structure

```text
.
├── self_pruning_cifar10.py
├── README.md
├── requirements.txt
├── .gitignore
└── outputs/
    └── best_model_gate_histogram.png
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

On this machine, the script was tested with:

```powershell
& 'C:\orange\python.exe' '.\self_pruning_cifar10.py' --epochs 1 --subset-size 256 --batch-size 64 --num-workers 0
```

## Quick Run

Use this command for a fast smoke test:

```powershell
& 'C:\orange\python.exe' '.\self_pruning_cifar10.py' --epochs 1 --subset-size 256 --batch-size 64 --num-workers 0
```

## Full Experiment

Use this command for a more meaningful experiment:

```powershell
& 'C:\orange\python.exe' '.\self_pruning_cifar10.py' --epochs 20 --batch-size 128 --num-workers 0 --lambdas 0.001 0.01 0.1
```

The script automatically downloads CIFAR-10 into the `data/` folder.

## Example Results

One completed experiment produced:

```text
Lambda | Best Val Acc (%) | Test Acc (%) | Sparsity (%)
-------+------------------+--------------+-------------
0.001  | 54.86            | 54.98        | 0.00
0.01   | 53.38            | 53.87        | 0.00
0.1    | 53.90            | 53.11        | 0.00
```

The best accuracy was achieved with `lambda = 0.001`.

## Important Observation

The model trained successfully and reached about 55% CIFAR-10 test accuracy. However, strict hard sparsity remained 0% when measuring gates below `1e-2`.

This means the training pipeline works, but the learned gates did not become small enough to count as hard-pruned under the current threshold. Stronger regularization, longer training, or softer sparsity thresholds may produce more visible pruning.

## Output

The gate histogram is saved at:

```text
outputs/best_model_gate_histogram.png
```

This plot helps inspect whether gate values are moving toward zero.

## Notes

- `data/` is ignored by Git because CIFAR-10 is downloaded automatically.
- Python cache files and model checkpoints are ignored.
- The code avoids `nn.Linear` for the core layer logic and implements the linear operation manually.
