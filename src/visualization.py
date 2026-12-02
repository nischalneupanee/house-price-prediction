"""Reusable Matplotlib/Seaborn visualizations for evaluation, EDA, and insights."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def plot_actual_vs_predicted(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create an Actual vs. Predicted scatter plot with an ideal reference line."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(
        y_true_arr,
        y_pred_arr,
        alpha=0.28,
        s=16,
        color="#1f6feb",
        edgecolors="none",
        label="Test Predictions",
    )

    min_val = float(min(y_true_arr.min(), y_pred_arr.min()))
    max_val = float(max(y_true_arr.max(), y_pred_arr.max()))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="#d1242f",
        linestyle="--",
        linewidth=2,
        label="Ideal Prediction (y = x)",
    )

    ax.set_title(f"Actual vs. Predicted Median House Value ({model_name})", fontsize=12, pad=12)
    ax.set_xlabel("Actual MedHouseVal ($100,000s)")
    ax.set_ylabel("Predicted MedHouseVal ($100,000s)")
    ax.legend(frameon=True)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_residuals(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create a two-panel residual diagnostic figure (histogram + residuals vs predicted)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(residuals, bins=45, kde=True, ax=axes[0], color="#2ea043")
    axes[0].axvline(0.0, color="#d1242f", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residual Distribution ({model_name})", fontsize=11)
    axes[0].set_xlabel("Residual = Actual - Predicted ($100,000s)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(
        y_pred_arr,
        residuals,
        alpha=0.25,
        s=14,
        color="#8250df",
        edgecolors="none",
    )
    axes[1].axhline(0.0, color="#d1242f", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Residuals vs. Predicted ({model_name})", fontsize=11)
    axes[1].set_xlabel("Predicted MedHouseVal ($100,000s)")
    axes[1].set_ylabel("Residual ($100,000s)")

    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_coefficients(
    coef_df: pd.DataFrame,
    model_name: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot standardized linear/ridge regression coefficients horizontally."""
    ordered = coef_df.sort_values("coefficient", ascending=True)
    colors = ["#d1242f" if c < 0 else "#1f6feb" for c in ordered["coefficient"]]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh(ordered["feature"], ordered["coefficient"], color=colors, height=0.62)
    ax.axvline(0.0, color="#57606a", linewidth=1.0)
    ax.set_title(
        f"Standardized Feature Coefficients ({model_name})",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Coefficient Value (per 1 SD change in feature)")
    ax.set_ylabel("Feature")

    for bar in bars:
        width = bar.get_width()
        offset = 0.02 if width >= 0 else -0.02
        ha = "left" if width >= 0 else "right"
        ax.text(
            width + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{width:+.3f}",
            va="center",
            ha=ha,
            fontsize=9,
        )

    x_min, x_max = ax.get_xlim()
    pad = max(abs(x_min), abs(x_max)) * 0.18
    ax.set_xlim(x_min - pad, x_max + pad)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot CV RMSE and Test R^2 comparison across trained candidate models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.barplot(
        data=comparison_df,
        x="model_name",
        y="cv_rmse_mean",
        hue="model_name",
        legend=False,
        palette="Blues_d",
        ax=axes[0],
    )
    axes[0].set_title("5-Fold CV RMSE (Lower is Better)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("CV RMSE ($100,000s)")
    axes[0].tick_params(axis="x", rotation=12)

    sns.barplot(
        data=comparison_df,
        x="model_name",
        y="test_r2",
        hue="model_name",
        legend=False,
        palette="Greens_d",
        ax=axes[1],
    )
    axes[1].set_title("Test R² Score (Higher is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("R² Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=12)

    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Create a correlation heatmap for the Data Explorer page."""
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Matrix", fontsize=12, pad=10)
    fig.tight_layout()
    return fig


def plot_feature_distribution(
    df: pd.DataFrame,
    column: str,
    bins: int = 40,
    color: str = "#1f6feb",
) -> plt.Figure:
    """Create a histogram + KDE plot for a selected column."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.histplot(df[column], bins=bins, kde=True, ax=ax, color=color)
    ax.set_title(f"Distribution of {column}", fontsize=11)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_feature_vs_target(
    df: pd.DataFrame,
    feature: str,
    target: str = "MedHouseVal",
) -> plt.Figure:
    """Create a scatter plot comparing a feature against the target."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(df[feature], df[target], alpha=0.2, s=12, color="#1f6feb", edgecolors="none")
    ax.set_title(f"{feature} vs. {target}", fontsize=11)
    ax.set_xlabel(feature)
    ax.set_ylabel(f"{target} ($100,000s)")
    fig.tight_layout()
    return fig
