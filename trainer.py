from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DiabetesMLP(nn.Module):
    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena la red de esta laptop y sincroniza sus parámetros federadamente."
    )
    default_csv = (
        Path(__file__).resolve().parent / "data" / "synthetic_diabetes_dataset_10000-v2.csv"
    )
    parser.add_argument(
        "--csv", default=str(default_csv), help="Ruta al archivo CSV con datos numéricos."
    )
    parser.add_argument("--target", default="Diagnosis", help="Columna binaria objetivo (0/1).")
    parser.add_argument("--rounds", type=int, default=10, help="Número de rondas federadas.")
    parser.add_argument("--local-epochs", type=int, default=1, help="Épocas locales por red y ronda.")
    parser.add_argument("--batch-size", type=int, default=1, help="Tamaño del lote local.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Tasa de aprendizaje de Adam.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para particiones e inicialización.")
    parser.add_argument("--host", default="127.0.0.1", help="Host del coordinador C++.")
    parser.add_argument("--port", type=int, default=5000, help="Puerto TCP del coordinador.")
    parser.add_argument(
        "--client-id",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="ID único de esta laptop (0, 1 o 2).",
    )
    parser.add_argument("--timeout-ms", type=int, default=120000, help="Tiempo máximo de espera de TCP.")
    parser.add_argument("--output-dir", default="outputs", help="Directorio para el registro y el modelo.")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Simula las tres laptops en este proceso sin conectarse al coordinador.",
    )
    args = parser.parse_args()
    if args.rounds <= 0 or args.local_epochs <= 0 or args.batch_size <= 0:
        parser.error("--rounds, --local-epochs y --batch-size deben ser positivos")
    if args.learning_rate <= 0 or args.timeout_ms <= 0 or not 1 <= args.port <= 65535:
        parser.error("la tasa de aprendizaje, el timeout y el puerto deben ser positivos")
    return args


def load_dataset(
    csv_path: Path, target_name: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read numeric features and a binary target from the CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"No existe el CSV: {csv_path}")
    frame = pd.read_csv(csv_path)
    if target_name not in frame.columns:
        raise ValueError(f"No existe la columna objetivo '{target_name}' en {csv_path}")
    if len(frame) < 30:
        raise ValueError(
            "Se requieren al menos 30 filas para dividir los datos entre tres clientes."
        )
    labels = pd.to_numeric(frame[target_name], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"La columna '{target_name}' debe contener únicamente valores 0 y 1, sin vacíos.")
    feature_frame = frame.drop(columns=[target_name]).copy()
    if feature_frame.empty:
        raise ValueError("El CSV debe incluir al menos una columna de características.")
    for column in feature_frame.columns:
        feature_frame[column] = pd.to_numeric(feature_frame[column], errors="raise")
    feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan)
    if feature_frame.isna().all(axis=0).any():
        empty = feature_frame.columns[feature_frame.isna().all(axis=0)].tolist()
        raise ValueError(f"Columnas sin ningún valor numérico: {empty}")
    return (
        feature_frame.to_numpy(dtype=np.float64),
        labels.to_numpy(dtype=np.int64),
        [str(column) for column in feature_frame.columns],
    )


def split_and_scale(
    raw_x: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Divide los datos en prueba y tres particiones deterministas de entrenamiento."""
    train_count = (math.floor(0.9 * len(y) / 3)) * 3
    if train_count <= 0 or len(y) - train_count <= 0:
        raise ValueError("No se pudo crear una separación 90/10 con tres redes.")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts.min() < 4:
        raise ValueError("Se requieren las dos clases y al menos cuatro ejemplos de cada clase.")
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), train_size=train_count, random_state=seed, stratify=y
    )
    x_train_raw, x_test_raw = raw_x[train_idx].copy(), raw_x[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]

    means = np.nanmean(x_train_raw, axis=0)
    if not np.isfinite(means).all():
        raise ValueError("No fue posible calcular medias para imputar las características.")
    x_train_raw = np.where(np.isnan(x_train_raw), means, x_train_raw)
    x_test_raw = np.where(np.isnan(x_test_raw), means, x_test_raw)
    scales = x_train_raw.std(axis=0)
    scales[scales == 0] = 1.0
    x_train = ((x_train_raw - means) / scales).astype(np.float32)
    x_test = ((x_test_raw - means) / scales).astype(np.float32)

    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1)
    # StratifiedKFold's second index set is the held-out fold; across all
    # three iterations those folds form three disjoint, equally sized shards.
    # Every laptop loads the same CSV and seed, so client IDs select the same shard everywhere.
    shards = [part for _, part in splitter.split(x_train, y_train)]
    if len({len(part) for part in shards}) != 1:
        raise RuntimeError("La partición de entrenamiento no quedó dividida en tres partes iguales.")
    return x_train, y_train, x_test, y_test, shards, means.astype(np.float32), scales.astype(np.float32)


def load_client_class(project_dir: Path) -> Any:
    candidates = [project_dir / "build" / "Release", project_dir / "build" / "Debug", project_dir / "build"]
    for directory in candidates:
        if directory.is_dir() and list(directory.glob("federated_client*")):
            sys.path.insert(0, str(directory))
            break
    try:
        from federated_client import ClientTCP
    except ImportError as exc:
        raise RuntimeError(
            "No se encontró la extensión federated_client. Compílala desde federated_diabetes "
            "con CMake y vuelve a ejecutar trainer.py, o usa --local-only."
        ) from exc
    return ClientTCP


def parameter_arrays(model: DiabetesMLP) -> dict[str, np.ndarray]:
    return {
        name: parameter.detach().cpu().numpy().astype(np.float32, copy=True)
        for name, parameter in model.named_parameters()
    }


def apply_averages(models: list[DiabetesMLP], averages: dict[str, Any]) -> None:
    expected = dict(models[0].named_parameters())
    if set(averages) != set(expected):
        raise ValueError("El coordinador devolvió un conjunto de parámetros incompleto o inesperado.")
    prepared: dict[str, torch.Tensor] = {}
    for name, parameter in expected.items():
        values = np.asarray(averages[name], dtype=np.float32)
        if tuple(values.shape) != tuple(parameter.shape) or not np.isfinite(values).all():
            raise ValueError(f"El promedio recibido para '{name}' tiene forma o valores inválidos.")
        prepared[name] = torch.as_tensor(values, dtype=parameter.dtype, device=parameter.device)
    # Todas las respuestas se validan antes de cambiar cualquiera de las redes.
    with torch.no_grad():
        for model in models:
            for name, parameter in model.named_parameters():
                parameter.copy_(prepared[name])


def local_average(models: list[DiabetesMLP]) -> dict[str, np.ndarray]:
    states = [parameter_arrays(model) for model in models]
    return {
        name: np.mean(np.stack([state[name] for state in states], axis=0), axis=0, dtype=np.float64).astype(np.float32)
        for name in states[0]
    }


def train_local_models(
    models: list[DiabetesMLP],
    x_train: np.ndarray,
    y_train: np.ndarray,
    shards: list[np.ndarray],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    client: Any | None,
    client_id: int,
) -> list[dict[str, float]]:
    """Entrena las redes locales y luego aplica el promedio recibido para la ronda."""
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    for round_index in range(1, rounds + 1):
        local_losses: list[float] = []
        for model_index, (model, shard) in enumerate(zip(models, shards)):
            features = torch.from_numpy(x_train[shard])
            labels = torch.from_numpy(y_train[shard].astype(np.float32).reshape(-1, 1))
            generator = torch.Generator().manual_seed(seed + round_index * 1009 + model_index)
            loader = DataLoader(
                TensorDataset(features, labels),
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            losses: list[float] = []
            model.train()
            for _ in range(local_epochs):
                for batch_x, batch_y in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(batch_x), batch_y)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach().item()))
            local_losses.append(float(np.mean(losses)))

        if client is None:
            averages = local_average(models)
        else:
            local_parameters = parameter_arrays(models[0])
            averages = client.synchronize(local_parameters, round_index, client_id)
        apply_averages(models, averages)
        mean_loss = float(np.mean(local_losses))
        history.append({"round": float(round_index), "mean_local_loss": mean_loss})
        print(f"Ronda {round_index}/{rounds} | pérdida local media: {mean_loss:.6f}")
    return history


def evaluate(model: DiabetesMLP, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    model.eval()
    x = torch.from_numpy(x_test)
    y = torch.from_numpy(y_test.astype(np.float32).reshape(-1, 1))
    with torch.no_grad():
        logits = model(x)
        loss = float(nn.functional.binary_cross_entropy_with_logits(logits, y).item())
        probabilities = torch.sigmoid(logits).cpu().numpy().reshape(-1)
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "loss": loss,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }


def main() -> None:
    """Carga la partición de esta laptop, entrena, sincroniza y guarda el modelo."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    csv_path = Path(args.csv).expanduser().resolve()
    x_raw, y, feature_names = load_dataset(csv_path, args.target)
    x_train, y_train, x_test, y_test, shards, means, scales = split_and_scale(x_raw, y, args.seed)
    print(
        f"Datos: {len(y)} | entrenamiento: {len(y_train)} "
        f"({len(shards[0])} por red) | prueba: {len(y_test)}"
    )

    initial = DiabetesMLP(x_train.shape[1])
    # --local-only simulates all clients in one process; normal mode runs one model per laptop.
    models = [copy.deepcopy(initial) for _ in range(3)] if args.local_only else [initial]
    client_shards = shards if args.local_only else [shards[args.client_id]]
    client = None
    if not args.local_only:
        ClientTCP = load_client_class(Path(__file__).resolve().parent)
        client = ClientTCP(args.host, args.port, args.timeout_ms)
    try:
        history = train_local_models(
            models,
            x_train,
            y_train,
            client_shards,
            args.rounds,
            args.local_epochs,
            args.batch_size,
            args.learning_rate,
            args.seed,
            client,
            args.client_id,
        )
    finally:
        if client is not None:
            client.close()

    metrics = evaluate(models[0], x_test, y_test)
    print("Evaluación en prueba: " + " | ".join(f"{name}={value:.4f}" for name, value in metrics.items()))
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["round", "mean_local_loss"])
        writer.writeheader()
        writer.writerows(history)
    checkpoint_path = output_dir / "final_model.pt"
    torch.save(
        {
            "state_dict": models[0].state_dict(),
            "feature_names": feature_names,
            "imputation_means": means,
            "scales": scales,
            "target": args.target,
            "rounds": args.rounds,
            "metrics": metrics,
        },
        checkpoint_path,
    )
    print(f"Registro: {log_path}\nModelo: {checkpoint_path}")


if __name__ == "__main__":
    main()
