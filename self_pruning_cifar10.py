import argparse
import copy
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms


def configure_console_encoding() -> None:
    """Use UTF-8 when the host terminal supports runtime reconfiguration."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PrunableLinear(nn.Module):
    """A fully connected layer with learnable sigmoid gates on each weight."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize trainable parameters with stable defaults."""
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

        # Zero logits produce gates near 0.5, which gives the model room to
        # learn useful connections while still making sparsity optimization active.
        nn.init.zeros_(self.gate_scores)

    def gate_values(self) -> Tensor:
        """Return sigmoid-transformed gate values in [0, 1]."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: Tensor) -> Tensor:
        gates = self.gate_values()
        pruned_weight = self.weight * gates

        # Implement the linear operation manually instead of using nn.Linear.
        output = x.matmul(pruned_weight.t())
        output = output + self.bias
        return output


class PrunableMLP(nn.Module):
    """A simple feedforward network for CIFAR-10 classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()

        layer_dims = [input_dim, *hidden_dims, num_classes]
        self.layers = nn.ModuleList(
            PrunableLinear(layer_dims[index], layer_dims[index + 1])
            for index in range(len(layer_dims) - 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.view(x.size(0), -1)
        for layer_index, layer in enumerate(self.layers):
            x = layer(x)
            if layer_index < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def sparsity_loss(self) -> Tensor:
        """L1 penalty over all gate values."""
        penalties = [layer.gate_values().abs().sum() for layer in self.layers]
        return torch.stack(penalties).sum()

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """Percentage of gates smaller than the given threshold."""
        all_gates = torch.cat(
            [layer.gate_values().detach().flatten().cpu() for layer in self.layers]
        )
        sparse_fraction = (all_gates < threshold).float().mean().item()
        return sparse_fraction * 100.0

    def all_gate_values(self) -> Tensor:
        """Flattened gate values for analysis and visualization."""
        return torch.cat(
            [layer.gate_values().detach().flatten().cpu() for layer in self.layers]
        )


@dataclass
class EpochMetrics:
    epoch: int
    train_total_loss: float
    train_ce_loss: float
    train_sparsity_loss: float
    validation_accuracy: float


@dataclass
class ExperimentResult:
    lambda_sparse: float
    test_accuracy: float
    sparsity_percent: float
    best_validation_accuracy: float
    history: List[EpochMetrics]
    best_state_dict: Dict[str, Tensor]


def create_data_loaders(
    data_root: Path,
    batch_size: int,
    validation_fraction: float,
    num_workers: int,
    subset_size: Optional[int],
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create training, validation, and test data loaders for CIFAR-10."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616),
            ),
        ]
    )

    train_dataset: Dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset: Dataset = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )

    if subset_size is not None:
        subset_size = min(subset_size, len(train_dataset))
        train_dataset = Subset(train_dataset, list(range(subset_size)))

        test_subset_size = max(1, subset_size // 5)
        test_subset_size = min(test_subset_size, len(test_dataset))
        test_dataset = Subset(test_dataset, list(range(test_subset_size)))

    validation_size = int(len(train_dataset) * validation_fraction)
    train_size = len(train_dataset) - validation_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, validation_dataset = random_split(
        train_dataset,
        [train_size, validation_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader, test_loader


def accuracy_from_logits(logits: Tensor, targets: Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item() * 100.0


def evaluate_model(
    model: PrunableMLP,
    data_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute classification accuracy on a dataset."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(inputs)
            predictions = logits.argmax(dim=1)

            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    return 100.0 * correct / max(total, 1)


def train_one_epoch(
    model: PrunableMLP,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparse: float,
) -> Tuple[float, float, float]:
    """Train for one epoch and return average loss components."""
    model.train()

    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_sparsity_loss = 0.0
    sample_count = 0

    for inputs, targets in data_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs)
        ce_loss = criterion(logits, targets)
        sparsity_loss = model.sparsity_loss()
        total_loss = ce_loss + lambda_sparse * sparsity_loss

        total_loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        sample_count += batch_size
        running_total_loss += total_loss.item() * batch_size
        running_ce_loss += ce_loss.item() * batch_size
        running_sparsity_loss += sparsity_loss.item() * batch_size

    average_total_loss = running_total_loss / max(sample_count, 1)
    average_ce_loss = running_ce_loss / max(sample_count, 1)
    average_sparsity_loss = running_sparsity_loss / max(sample_count, 1)
    return average_total_loss, average_ce_loss, average_sparsity_loss


def run_experiment(
    lambda_sparse: float,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    hidden_dims: List[int],
    learning_rate: float,
    epochs: int,
) -> ExperimentResult:
    """Train and evaluate a model for a single sparsity coefficient."""
    model = PrunableMLP(input_dim=3 * 32 * 32, hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: List[EpochMetrics] = []
    best_validation_accuracy = -1.0
    best_state_dict: Dict[str, Tensor] = {}

    for epoch in range(1, epochs + 1):
        train_total_loss, train_ce_loss, train_sparsity_loss = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            lambda_sparse=lambda_sparse,
        )
        validation_accuracy = evaluate_model(model, validation_loader, device)

        history.append(
            EpochMetrics(
                epoch=epoch,
                train_total_loss=train_total_loss,
                train_ce_loss=train_ce_loss,
                train_sparsity_loss=train_sparsity_loss,
                validation_accuracy=validation_accuracy,
            )
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state_dict = copy.deepcopy(model.state_dict())

        print(
            f"[lambda={lambda_sparse:.4g}] "
            f"epoch {epoch:02d}/{epochs} | "
            f"train_total={train_total_loss:.4f} | "
            f"train_ce={train_ce_loss:.4f} | "
            f"train_sparse={train_sparsity_loss:.4f} | "
            f"val_acc={validation_accuracy:.2f}%"
        )

    model.load_state_dict(best_state_dict)
    test_accuracy = evaluate_model(model, test_loader, device)
    sparsity_percent = model.compute_sparsity()

    return ExperimentResult(
        lambda_sparse=lambda_sparse,
        test_accuracy=test_accuracy,
        sparsity_percent=sparsity_percent,
        best_validation_accuracy=best_validation_accuracy,
        history=history,
        best_state_dict=best_state_dict,
    )


def save_gate_histogram(model: PrunableMLP, output_path: Path, bins: int = 50) -> None:
    """Save a histogram of gate values for visual inspection."""
    gate_values = model.all_gate_values().numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=bins, color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.title("Histogram of Learned Gate Values")
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def print_results_table(results: List[ExperimentResult]) -> None:
    """Print a compact experiment summary table."""
    headers = ["Lambda", "Best Val Acc (%)", "Test Acc (%)", "Sparsity (%)"]
    rows = [
        [
            f"{result.lambda_sparse:.4g}",
            f"{result.best_validation_accuracy:.2f}",
            f"{result.test_accuracy:.2f}",
            f"{result.sparsity_percent:.2f}",
        ]
        for result in results
    ]

    column_widths = []
    for index, header in enumerate(headers):
        max_row_width = max(len(row[index]) for row in rows) if rows else 0
        column_widths.append(max(len(header), max_row_width))

    def format_row(values: List[str]) -> str:
        return " | ".join(
            value.ljust(column_widths[index]) for index, value in enumerate(values)
        )

    separator = "-+-".join("-" * width for width in column_widths)
    print("\nExperiment Summary")
    print(format_row(headers))
    print(separator)
    for row in rows:
        print(format_row(row))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a self-pruning MLP on CIFAR-10 with learnable gates."
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[512, 256],
        help="Hidden layer widths for the MLP.",
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[1e-4, 1e-3, 1e-2],
        help="Sparsity penalty coefficients to evaluate.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Optional training subset size for quick experiments.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--histogram-path",
        type=Path,
        default=Path("./outputs/best_model_gate_histogram.png"),
    )
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, validation_loader, test_loader = create_data_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        num_workers=args.num_workers,
        subset_size=args.subset_size,
        seed=args.seed,
    )

    results: List[ExperimentResult] = []
    best_result: Optional[ExperimentResult] = None

    for lambda_sparse in args.lambdas:
        result = run_experiment(
            lambda_sparse=lambda_sparse,
            train_loader=train_loader,
            validation_loader=validation_loader,
            test_loader=test_loader,
            device=device,
            hidden_dims=args.hidden_dims,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
        )
        results.append(result)

        if best_result is None or result.best_validation_accuracy > best_result.best_validation_accuracy:
            best_result = result

    results.sort(key=lambda result: result.lambda_sparse)
    print_results_table(results)

    if best_result is None:
        raise RuntimeError("No experiment results were produced.")

    best_model = PrunableMLP(input_dim=3 * 32 * 32, hidden_dims=args.hidden_dims).to(device)
    best_model.load_state_dict(best_result.best_state_dict)
    save_gate_histogram(best_model.cpu(), args.histogram_path)

    print(
        f"\nBest lambda: {best_result.lambda_sparse:.4g} | "
        f"best_val_acc={best_result.best_validation_accuracy:.2f}% | "
        f"test_acc={best_result.test_accuracy:.2f}% | "
        f"sparsity={best_result.sparsity_percent:.2f}%"
    )
    print(f"Gate histogram saved to: {args.histogram_path.resolve()}")


if __name__ == "__main__":
    main()
