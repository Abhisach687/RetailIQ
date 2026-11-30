"""A PyTorch MLP for seven-day normalized-sales forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from src.data import (
    ID_FEATURES,
    RetailPanel,
    TARGET,
    attach_mase_scale,
    rows_for_window,
)
from src.evaluation import calculate_metrics
from src.models.neural_common import (
    TabularPreprocessor,
    choose_device,
    seed_everything,
)


DEFAULT_PARAMETERS: dict[str, Any] = {
    "hidden_sizes": [256, 128],
    "activation": "relu",
    "dropout": 0.15,
    "embedding_multiplier": 1.0,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 1024,
    "optimizer": "adamw",
}


class TabularMLP(nn.Module):
    """Combine categorical ID embeddings and scaled numeric features."""

    def __init__(
        self,
        category_sizes: list[int],
        embedding_dimensions: list[int],
        numeric_feature_count: int,
        hidden_sizes: list[int],
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                # Code zero means "unknown in this training fold". Keep that
                # embedding fixed at zero instead of assigning it a random ID effect.
                nn.Embedding(category_size, embedding_size, padding_idx=0)
                for category_size, embedding_size in zip(
                    category_sizes, embedding_dimensions
                )
            ]
        )

        input_size = numeric_feature_count + sum(embedding_dimensions)
        layers: list[nn.Module] = []
        for width in hidden_sizes:
            layers.append(nn.Linear(input_size, width))
            # LayerNorm behaves consistently for both small and large batches.
            layers.append(nn.LayerNorm(width))
            layers.append(nn.ReLU() if activation == "relu" else nn.GELU())
            layers.append(nn.Dropout(dropout))
            input_size = width
        layers.append(nn.Linear(input_size, 1))
        self.regression_layers = nn.Sequential(*layers)

    def forward(
        self,
        categorical_values: torch.Tensor,
        numeric_values: torch.Tensor,
    ) -> torch.Tensor:
        """Return one continuous sales forecast for each input row."""
        embedded_ids = [
            embedding(categorical_values[:, column_index])
            for column_index, embedding in enumerate(self.embeddings)
        ]
        joined_features = torch.cat([numeric_values, *embedded_ids], dim=1)
        return self.regression_layers(joined_features).squeeze(1)


@dataclass
class PreparedFold:
    """Hold fold-specific arrays so tuning candidates share identical inputs."""

    panel: RetailPanel
    origin: pd.Timestamp
    preprocessor: TabularPreprocessor
    train_categories: torch.Tensor
    train_numeric: torch.Tensor
    train_target: torch.Tensor
    validation_categories: torch.Tensor
    validation_numeric: torch.Tensor
    validation_target: torch.Tensor
    target_rows: pd.DataFrame


@dataclass
class MLPFoldFit:
    """Training outputs for one chronological fold."""

    model: TabularMLP
    preprocessor: TabularPreprocessor
    predictions: pd.DataFrame
    train_mae: float
    train_rmse: float
    best_epoch: int
    learning_curve: pd.DataFrame


def prepare_validation_fold(
    panel: RetailPanel,
    origin: pd.Timestamp,
    *,
    max_train_rows: int,
    random_state: int,
) -> PreparedFold:
    """Build and preprocess one fold without looking beyond its forecast origin."""
    train_features, train_target = panel.training_examples(
        cutoff=origin,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    target_rows = rows_for_window(panel.frame, origin)
    validation_features, validation_target = panel.forecast_examples(
        target_rows, origin
    )

    # ID vocabularies use only rows available at this fold's origin. The
    # numeric scaler is fitted only on the sampled fold training features.
    available_ids = panel.frame.loc[
        panel.frame["dt"] <= origin.normalize(), ID_FEATURES
    ]
    preprocessor = TabularPreprocessor.fit(
        train_features,
        train_target,
        available_ids,
    )
    train_categories, train_numeric = preprocessor.transform(train_features)
    validation_categories, validation_numeric = preprocessor.transform(
        validation_features
    )

    return PreparedFold(
        panel=panel,
        origin=origin,
        preprocessor=preprocessor,
        train_categories=torch.from_numpy(train_categories),
        train_numeric=torch.from_numpy(train_numeric),
        train_target=torch.from_numpy(preprocessor.scaled_target(train_target)),
        validation_categories=torch.from_numpy(validation_categories),
        validation_numeric=torch.from_numpy(validation_numeric),
        validation_target=torch.from_numpy(
            preprocessor.scaled_target(validation_target)
        ),
        target_rows=target_rows.reset_index(drop=True),
    )


def _new_model(
    preprocessor: TabularPreprocessor,
    parameters: dict[str, Any],
) -> TabularMLP:
    """Create a fresh network using the fold's ID vocabulary sizes."""
    return TabularMLP(
        category_sizes=[
            len(preprocessor.category_values[column]) + 1
            for column in preprocessor.categorical_columns
        ],
        embedding_dimensions=preprocessor.embedding_dimensions(
            float(parameters["embedding_multiplier"])
        ),
        numeric_feature_count=2 * len(preprocessor.numeric_columns),
        hidden_sizes=[int(width) for width in parameters["hidden_sizes"]],
        activation=str(parameters["activation"]),
        dropout=float(parameters["dropout"]),
    )


def _predict_scaled(
    model: TabularMLP,
    categories: torch.Tensor,
    numeric: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int,
) -> np.ndarray:
    """Predict in batches so the full validation set need not fit on the GPU."""
    model.eval()
    batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(categories), batch_size):
            stop = min(start + batch_size, len(categories))
            prediction = model(
                categories[start:stop].to(device),
                numeric[start:stop].to(device),
            )
            batches.append(prediction.detach().cpu().numpy())
    return np.concatenate(batches).astype(np.float32, copy=False)


def _evaluate_scaled(
    model: TabularMLP,
    categories: torch.Tensor,
    numeric: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
    target_scale: float,
    target_center: float,
    *,
    batch_size: int,
) -> tuple[float, float]:
    """Return MAE and RMSE in the original normalized-sales units."""
    prediction = _predict_scaled(
        model, categories, numeric, device, batch_size=batch_size
    )
    actual = target.numpy() * target_scale + target_center
    # A sales forecast cannot be negative, so score the clipped output just as
    # the saved prediction files and other models are scored.
    prediction = np.maximum(prediction * target_scale + target_center, 0)
    error = prediction - actual
    return float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2)))


def fit_prepared_fold(
    prepared: PreparedFold,
    parameters: dict[str, Any] | None = None,
    *,
    max_epochs: int = 40,
    patience: int = 7,
    random_state: int = 42,
    model_name: str = "mlp",
    show_progress: bool = False,
) -> MLPFoldFit:
    """Fit an MLP and stop when its validation loss stops improving."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be at least one.")
    if patience < 1:
        raise ValueError("patience must be at least one.")
    chosen_parameters = dict(DEFAULT_PARAMETERS)
    chosen_parameters.update(parameters or {})
    seed_everything(random_state)
    device = choose_device()
    model = _new_model(prepared.preprocessor, chosen_parameters).to(device)

    optimizer_name = str(chosen_parameters["optimizer"]).lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(chosen_parameters["learning_rate"]),
            weight_decay=float(chosen_parameters["weight_decay"]),
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(chosen_parameters["learning_rate"]),
            weight_decay=float(chosen_parameters["weight_decay"]),
        )

    batch_size = int(chosen_parameters["batch_size"])
    pin_memory = device.type == "cuda"
    random_generator = torch.Generator().manual_seed(random_state)
    training_data = TensorDataset(
        prepared.train_categories,
        prepared.train_numeric,
        prepared.train_target,
    )
    training_batches = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=random_generator,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )
    loss_function = nn.L1Loss()
    target_scale = prepared.preprocessor.target_scale
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_train_mae = float("nan")
    best_epoch = 0
    epochs_without_improvement = 0
    curve_rows: list[dict[str, Any]] = []

    epoch_bar = tqdm(
        range(1, max_epochs + 1),
        desc=f"{model_name} {prepared.origin.date()}",
        unit="epoch",
        leave=False,
        disable=not show_progress,
    )
    for epoch in epoch_bar:
        model.train()
        absolute_error_total = 0.0
        seen_rows = 0

        for categories, numeric, target in training_batches:
            categories = categories.to(device, non_blocking=pin_memory)
            numeric = numeric.to(device, non_blocking=pin_memory)
            target = target.to(device, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(categories, numeric)
            loss = loss_function(prediction, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            original_prediction = (
                prediction.detach() * target_scale
                + prepared.preprocessor.target_center
            ).clamp_min(0)
            original_target = (
                target * target_scale + prepared.preprocessor.target_center
            )
            absolute_error_total += torch.abs(
                original_prediction - original_target
            ).sum().item()
            seen_rows += len(target)

        train_loss = absolute_error_total / max(seen_rows, 1)
        validation_loss, _ = _evaluate_scaled(
            model,
            prepared.validation_categories,
            prepared.validation_numeric,
            prepared.validation_target,
            device,
            target_scale,
            prepared.preprocessor.target_center,
            batch_size=max(batch_size, 4096),
        )
        scheduler.step(validation_loss)

        fold_name = prepared.origin.date().isoformat()
        curve_rows.extend(
            [
                {
                    "fold": fold_name,
                    "iteration": epoch,
                    "split": "training",
                    "loss": train_loss,
                },
                {
                    "fold": fold_name,
                    "iteration": epoch,
                    "split": "validation",
                    "loss": validation_loss,
                },
            ]
        )

        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_train_mae = train_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_bar.set_postfix(
            train_mae=f"{train_loss:.4f}",
            validation_mae=f"{validation_loss:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("MLP training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)

    # Measure training error at the same best epoch used for validation.
    train_mae, train_rmse = _evaluate_scaled(
        model,
        prepared.train_categories,
        prepared.train_numeric,
        prepared.train_target,
        device,
        target_scale,
        prepared.preprocessor.target_center,
        batch_size=max(batch_size, 4096),
    )
    scaled_prediction = _predict_scaled(
        model,
        prepared.validation_categories,
        prepared.validation_numeric,
        device,
        batch_size=max(batch_size, 4096),
    )
    prediction = np.maximum(
        prepared.preprocessor.restore_target(scaled_prediction), 0
    )

    output = prepared.target_rows[
        ["city_id", "store_id", "product_id", "dt", TARGET]
    ].copy()
    output = output.rename(columns={TARGET: "actual"})
    output["prediction"] = prediction
    output["model"] = model_name
    output["fold_origin"] = prepared.origin.date().isoformat()
    output["horizon_day"] = (
        output["dt"] - prepared.origin
    ).dt.days.astype(np.int8)
    output = attach_mase_scale(prepared.panel, output, prepared.origin)
    return MLPFoldFit(
        model=model,
        preprocessor=prepared.preprocessor,
        predictions=output,
        train_mae=train_mae if np.isfinite(train_mae) else best_train_mae,
        train_rmse=train_rmse,
        best_epoch=best_epoch,
        learning_curve=pd.DataFrame(curve_rows),
    )


def fit_validation_fold(
    panel: RetailPanel,
    origin: pd.Timestamp,
    parameters: dict[str, Any] | None = None,
    *,
    max_train_rows: int = 1_000_000,
    max_epochs: int = 40,
    patience: int = 7,
    random_state: int = 42,
    model_name: str = "mlp",
    show_progress: bool = False,
) -> MLPFoldFit:
    """Prepare features and fit one leakage-safe chronological fold."""
    prepared = prepare_validation_fold(
        panel,
        origin,
        max_train_rows=max_train_rows,
        random_state=random_state,
    )
    fit = fit_prepared_fold(
        prepared,
        parameters,
        max_epochs=max_epochs,
        patience=patience,
        random_state=random_state,
        model_name=model_name,
        show_progress=show_progress,
    )
    return fit


def fit_final_model(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    parameters: dict[str, Any],
    *,
    epochs: int,
    max_train_rows: int = 1_000_000,
    random_state: int = 42,
    model_name: str = "mlp",
    show_progress: bool = True,
) -> tuple[TabularMLP, TabularPreprocessor, pd.DataFrame, dict[str, float | int]]:
    """Refit on train.parquet, then score eval.parquet exactly once."""
    seed_everything(random_state)
    final_origin = panel.end_date
    train_features, train_target = panel.training_examples(
        cutoff=final_origin,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    available_ids = panel.frame.loc[
        panel.frame["dt"] <= final_origin, ID_FEATURES
    ]
    preprocessor = TabularPreprocessor.fit(
        train_features,
        train_target,
        available_ids,
    )
    train_categories, train_numeric = preprocessor.transform(train_features)
    training_data = TensorDataset(
        torch.from_numpy(train_categories),
        torch.from_numpy(train_numeric),
        torch.from_numpy(preprocessor.scaled_target(train_target)),
    )

    validation_features, _ = panel.forecast_examples(evaluation, final_origin)
    validation_categories, validation_numeric = preprocessor.transform(
        validation_features
    )

    device = choose_device()
    model = _new_model(preprocessor, parameters).to(device)
    optimizer_name = str(parameters["optimizer"]).lower()
    optimizer_class = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )
    batch_size = int(parameters["batch_size"])
    pin_memory = device.type == "cuda"
    random_generator = torch.Generator().manual_seed(random_state)
    training_batches = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=random_generator,
    )
    progress = tqdm(
        range(1, max(1, epochs) + 1),
        desc="Final MLP fit",
        unit="epoch",
        leave=False,
        disable=not show_progress,
    )
    loss_function = nn.L1Loss()
    for _epoch in progress:
        model.train()
        absolute_error_total = 0.0
        seen_rows = 0
        for categories, numeric, target in training_batches:
            categories = categories.to(device, non_blocking=pin_memory)
            numeric = numeric.to(device, non_blocking=pin_memory)
            target = target.to(device, non_blocking=pin_memory)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(categories, numeric)
            loss = loss_function(prediction, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            original_prediction = (
                prediction.detach() * preprocessor.target_scale
                + preprocessor.target_center
            ).clamp_min(0)
            original_target = (
                target * preprocessor.target_scale + preprocessor.target_center
            )
            absolute_error_total += torch.abs(
                original_prediction - original_target
            ).sum().item()
            seen_rows += len(target)
        progress.set_postfix(
            train_mae=f"{absolute_error_total / max(seen_rows, 1):.4f}"
        )

    model.eval()
    scaled_predictions = _predict_scaled(
        model,
        torch.from_numpy(validation_categories),
        torch.from_numpy(validation_numeric),
        device,
        batch_size=max(batch_size, 4096),
    )
    predictions = np.maximum(preprocessor.restore_target(scaled_predictions), 0)
    output = evaluation[
        ["city_id", "store_id", "product_id", "dt", TARGET]
    ].reset_index(drop=True).copy()
    output = output.rename(columns={TARGET: "actual"})
    output["prediction"] = predictions
    output["model"] = model_name
    output["fold_origin"] = final_origin.date().isoformat()
    output["horizon_day"] = (
        output["dt"] - final_origin
    ).dt.days.astype(np.int8)
    output = attach_mase_scale(panel, output, final_origin)
    holdout_metrics = calculate_metrics(output)
    return model, preprocessor, output, holdout_metrics
