"""Visualization module.

Provides functions for exploratory data analysis and results plotting.
All charts are saved to the ``reports/figures/`` directory with meaningful
titles and labeled axes.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Directory where figures are saved, relative to the project root.
FIGURES_DIR = os.path.join("reports", "figures")

# Styling for readable, professional charts.
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


def _ensure_figures_dir() -> str:
    """Create the figures directory if it does not exist and return its path."""
    abs_dir = os.path.abspath(FIGURES_DIR)
    os.makedirs(abs_dir, exist_ok=True)
    return abs_dir


def _save_figure(fig, filename: str) -> str:
    """Save a matplotlib figure to the figures directory.

    Args:
        fig: Matplotlib figure object.
        filename: Output filename (e.g. 'pass_fail_distribution.png').

    Returns:
        Absolute path to the saved file.
    """
    figures_dir = _ensure_figures_dir()
    path = os.path.join(figures_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pass_fail_distribution(df: pd.DataFrame) -> str:
    """Plot the distribution of Pass versus Fail students.

    Args:
        df: Input pandas DataFrame containing the ``performance`` column.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    counts = df["performance"].value_counts().reindex(["Pass", "Fail"])
    colors = ["#2ecc71", "#e74c3c"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black")
    ax.set_title("Pass versus Fail Distribution")
    ax.set_xlabel("Performance")
    ax.set_ylabel("Number of Students")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{int(height)}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    return _save_figure(fig, "pass_fail_distribution.png")


def plot_study_hours_distribution(df: pd.DataFrame) -> str:
    """Plot the distribution of study hours.

    Args:
        df: Input pandas DataFrame containing the ``study_hours`` column.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    ax.hist(df["study_hours"], bins=15, color="#3498db", edgecolor="black", alpha=0.8)
    ax.set_title("Study Hours Distribution")
    ax.set_xlabel("Study Hours per Day")
    ax.set_ylabel("Number of Students")
    return _save_figure(fig, "study_hours_distribution.png")


def plot_attendance_distribution(df: pd.DataFrame) -> str:
    """Plot the distribution of attendance rate.

    Args:
        df: Input pandas DataFrame containing the ``attendance_rate`` column.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    ax.hist(df["attendance_rate"], bins=15, color="#9b59b6", edgecolor="black", alpha=0.8)
    ax.set_title("Attendance Rate Distribution")
    ax.set_xlabel("Attendance Rate (%)")
    ax.set_ylabel("Number of Students")
    return _save_figure(fig, "attendance_distribution.png")


def plot_previous_scores_distribution(df: pd.DataFrame) -> str:
    """Plot the distribution of previous scores.

    Args:
        df: Input pandas DataFrame containing the ``previous_score`` column.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    ax.hist(df["previous_score"], bins=15, color="#f39c12", edgecolor="black", alpha=0.8)
    ax.set_title("Previous Scores Distribution")
    ax.set_xlabel("Previous Score")
    ax.set_ylabel("Number of Students")
    return _save_figure(fig, "previous_scores_distribution.png")


def plot_study_hours_vs_final_score(df: pd.DataFrame) -> str:
    """Plot the relationship between study hours and final scores.

    Args:
        df: Input pandas DataFrame containing ``study_hours`` and
            ``final_score`` columns.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    ax.scatter(df["study_hours"], df["final_score"],
               c=df["performance"].map({"Pass": "#2ecc71", "Fail": "#e74c3c"}),
               alpha=0.7, edgecolor="black", s=50)
    ax.set_title("Study Hours versus Final Score")
    ax.set_xlabel("Study Hours per Day")
    ax.set_ylabel("Final Score")
    # Legend handles
    import matplotlib.patches as mpatches
    pass_patch = mpatches.Patch(color="#2ecc71", label="Pass")
    fail_patch = mpatches.Patch(color="#e74c3c", label="Fail")
    ax.legend(handles=[pass_patch, fail_patch], title="Performance")
    return _save_figure(fig, "study_hours_vs_final_score.png")


def plot_attendance_vs_performance(df: pd.DataFrame) -> str:
    """Plot the relationship between attendance rate and performance.

    Uses a box plot to compare attendance rates for Pass versus Fail students.

    Args:
        df: Input pandas DataFrame containing ``attendance_rate`` and
            ``performance`` columns.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots()
    sns.boxplot(x="performance", y="attendance_rate", data=df,
                hue="performance", palette={"Pass": "#2ecc71", "Fail": "#e74c3c"},
                legend=False, ax=ax)
    ax.set_title("Attendance Rate versus Performance")
    ax.set_xlabel("Performance")
    ax.set_ylabel("Attendance Rate (%)")
    return _save_figure(fig, "attendance_vs_performance.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Plot a correlation heatmap for numerical variables.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Path to the saved figure.
    """
    numerical_cols = [
        "study_hours", "attendance_rate", "previous_score",
        "assignments_completed", "sleep_hours", "final_score",
    ]
    available = [c for c in numerical_cols if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0,
                fmt=".2f", square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation Heatmap for Numerical Variables")
    return _save_figure(fig, "correlation_heatmap.png")


def plot_academic_factors_comparison(df: pd.DataFrame) -> str:
    """Compare academic factors between Pass and Fail students.

    Creates grouped bar charts showing the mean value of each academic
    factor for Pass versus Fail students.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Path to the saved figure.
    """
    factors = ["study_hours", "attendance_rate", "previous_score",
               "assignments_completed", "sleep_hours"]
    available = [c for c in factors if c in df.columns]

    grouped = df.groupby("performance")[available].mean()

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    colors = {"Pass": "#2ecc71", "Fail": "#e74c3c"}
    for idx, factor in enumerate(available):
        ax = axes[idx]
        x = np.arange(2)
        width = 0.35
        pass_vals = [grouped.loc["Pass", factor]] if "Pass" in grouped.index else [0]
        fail_vals = [grouped.loc["Fail", factor]] if "Fail" in grouped.index else [0]
        ax.bar(x[0] - width / 2, pass_vals, width, label="Pass",
               color=colors["Pass"], edgecolor="black")
        ax.bar(x[0] + width / 2, fail_vals, width, label="Fail",
               color=colors["Fail"], edgecolor="black")
        ax.set_title(factor.replace("_", " ").title())
        ax.set_xticks(x)
        ax.set_xticklabels(["Pass", "Fail"])
        ax.set_ylabel("Mean Value")
        ax.legend()

    fig.suptitle("Comparison of Academic Factors Between Pass and Fail Students",
                 fontsize=13, y=1.02)
    return _save_figure(fig, "academic_factors_comparison.png")


def generate_all_visualizations(df: pd.DataFrame) -> list[str]:
    """Generate all exploratory visualizations and save them to disk.

    Args:
        df: Input pandas DataFrame.

    Returns:
        List of absolute paths to the saved figures.
    """
    paths = []
    paths.append(plot_pass_fail_distribution(df))
    paths.append(plot_study_hours_distribution(df))
    paths.append(plot_attendance_distribution(df))
    paths.append(plot_previous_scores_distribution(df))
    paths.append(plot_study_hours_vs_final_score(df))
    paths.append(plot_attendance_vs_performance(df))
    paths.append(plot_correlation_heatmap(df))
    paths.append(plot_academic_factors_comparison(df))
    return paths
