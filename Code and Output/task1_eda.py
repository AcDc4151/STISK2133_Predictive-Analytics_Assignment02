"""TASK 1: DATASET EXPLORATION AND PREPARATION"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


DEFAULT_CSV = Path(__file__).resolve().parent / "SmartBuy_Customer_Product_Interactions.csv"


def plot_dashboard(
    df: pd.DataFrame,
    purchase_counts: pd.Series,
    by_preferred: pd.DataFrame,
    by_product: pd.DataFrame,
    category_crosstab: pd.DataFrame,
    view_stats: pd.DataFrame,
    output_path: Path,
    show: bool,
) -> None:
    """Create the requested EDA charts with Matplotlib."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("SmartBuy Customer–Product Interaction EDA", fontsize=18, fontweight="bold")

    # 1. Target class counts
    ax = axes[0, 0]
    labels = ["No purchase (0)", "Purchase (1)"]
    counts = [int(purchase_counts.get(0, 0)), int(purchase_counts.get(1, 0))]
    bars = ax.bar(labels, counts, color=["#F28E2B", "#4E79A7"], edgecolor="black", linewidth=0.6)
    for bar, value in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:,}", ha="center", va="bottom")
    ax.set_title("Purchase outcome distribution")
    ax.set_ylabel("Interactions")
    ax.tick_params(axis="x", labelrotation=12)

    # 2. Purchase rate by customer preference
    ax = axes[0, 1]
    pref = by_preferred["mean"].sort_values()
    bars = ax.barh(pref.index, pref.values, color="#4E79A7", edgecolor="black", linewidth=0.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, min(1.0, float(pref.max()) + 0.12))
    for bar, value in zip(bars, pref.values):
        ax.text(value + 0.005, bar.get_y() + bar.get_height()/2, f"{value:.1%}", va="center", fontsize=9)
    ax.set_title("Purchase rate by preferred category")
    ax.set_xlabel("Purchase rate")

    # 3. Purchase rate by product category
    ax = axes[0, 2]
    prod = by_product["mean"].sort_values()
    bars = ax.barh(prod.index, prod.values, color="#4E79A7", edgecolor="black", linewidth=0.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, min(1.0, float(prod.max()) + 0.12))
    for bar, value in zip(bars, prod.values):
        ax.text(value + 0.005, bar.get_y() + bar.get_height()/2, f"{value:.1%}", va="center", fontsize=9)
    ax.set_title("Purchase rate by product category")
    ax.set_xlabel("Purchase rate")

    # 4. Product price by purchase outcome
    ax = axes[1, 0]
    price_groups = [
        df.loc[df["purchase"].eq(k), "price_rm"].dropna()
        for k in (0, 1)
    ]
    box = ax.boxplot(price_groups, patch_artist=True, showmeans=True)
    for patch, color in zip(box["boxes"], ["#F28E2B", "#4E79A7"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
    for median in box["medians"]:
        median.set_color("black")
    ax.set_xticks([1, 2], ["No purchase (0)", "Purchase (1)"])
    ax.tick_params(axis="x", labelrotation=12)
    ax.set_title("Product price by purchase outcome")
    ax.set_ylabel("Price (RM)")

    # 5. Preferred category vs product category
    ax = axes[1, 1]
    matrix = category_crosstab.to_numpy()
    image = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(category_crosstab.columns)), category_crosstab.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(category_crosstab.index)), category_crosstab.index)
    ax.set_xlabel("Product category")
    ax.set_ylabel("Preferred category")
    ax.set_title("Preferred vs product category")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Interactions")
    threshold = matrix.max() * 0.55
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(
                col, row, f"{value:,}", ha="center", va="center", fontsize=8,
                color="white" if value > threshold else "#17324d",
            )

    # 6. Product views by purchase outcome
    ax = axes[1, 2]
    view_means = view_stats["mean"].reindex([0, 1])
    bars = ax.bar(labels, view_means.values, color=["#F28E2B", "#4E79A7"], edgecolor="black", linewidth=0.6)
    for bar, value in zip(bars, view_means.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")
    ax.set_title("Mean product views by purchase outcome")
    ax.set_ylabel("Views in last 30 days")
    ax.tick_params(axis="x", labelrotation=12)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Matplotlib dashboard saved to: {output_path.resolve()}")
    if show:
        plt.show()
    plt.close(fig)

def save_individual_charts(
    df,
    purchase_counts,
    by_preferred,
    by_product,
    category_crosstab,
    view_stats,
    output_dir,
):
    """Save each EDA chart as a separate PNG file."""

    # 1. Purchase Distribution
    plt.figure(figsize=(6, 4))
    labels = ["No Purchase (0)", "Purchase (1)"]
    counts = [
        int(purchase_counts.get(0, 0)),
        int(purchase_counts.get(1, 0))
    ]

    bars = plt.bar(
        labels,
        counts,
        color=["#F28E2B", "#4E79A7"],
        edgecolor="black",
        linewidth=0.6
    )

    for bar, value in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    plt.grid(axis="y", alpha=0.2)
    plt.gca().set_axisbelow(True)

    plt.title("Purchase Outcome Distribution")
    plt.ylabel("Interactions")
    plt.tight_layout()
    plt.savefig(output_dir / "purchase_distribution.png", dpi=300)
    plt.close()

    # 2. Purchase Rate by Preferred Category
    plt.figure(figsize=(8, 5))
    pref = by_preferred["mean"].sort_values()

    bars = plt.barh(
        pref.index,
        pref.values,
        color="#4E79A7",
        edgecolor="black",
        linewidth=0.6
    )

    plt.gca().xaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    for bar, value in zip(bars, pref.values):
        plt.text(
            value + 0.005,
            bar.get_y() + bar.get_height()/2,
            f"{value:.1%}",
            va="center",
            fontsize=9
        )

    plt.grid(axis="y", alpha=0.2)
    plt.gca().set_axisbelow(True)

    plt.title("Purchase Rate by Preferred Category")
    plt.xlabel("Purchase Rate")
    plt.tight_layout()
    plt.savefig(
        output_dir / "purchase_rate_preferred_category.png",
        dpi=300
    )
    plt.close()

    # 3. Purchase Rate by Product Category
    plt.figure(figsize=(8, 5))
    prod = by_product["mean"].sort_values()

    plt.barh(
        prod.index,
        prod.values,
        color="#4E79A7",
        edgecolor="black"
    )

    plt.title("Purchase Rate by Product Category")
    plt.xlabel("Purchase Rate")
    plt.tight_layout()
    plt.savefig(
        output_dir / "purchase_rate_product_category.png",
        dpi=300
    )
    plt.close()

    # 4. Price vs Purchase
    plt.figure(figsize=(6, 4))

    price_groups = [
        df.loc[df["purchase"].eq(0), "price_rm"].dropna(),
        df.loc[df["purchase"].eq(1), "price_rm"].dropna()
    ]

    box = plt.boxplot(
        price_groups,
        patch_artist=True,
        showmeans=True
    )

    for patch, color in zip(
        box["boxes"],
        ["#F28E2B", "#4E79A7"]
    ):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")

    for median in box["medians"]:
        median.set_color("black")

    plt.xticks(
        [1, 2],
        ["No Purchase (0)", "Purchase (1)"]
    )

    plt.title("Product Price by Purchase Outcome")
    plt.ylabel("Price (RM)")
    plt.tight_layout()
    plt.savefig(
        output_dir / "price_vs_purchase.png",
        dpi=300
    )
    plt.close()

    # 5. Preferred Category vs Product Category Heatmap
    plt.figure(figsize=(8, 6))

    matrix = category_crosstab.to_numpy()

    plt.imshow(
        matrix,
        cmap="Blues",
        aspect="auto"
    )

    plt.colorbar(label="Interactions")

    plt.xticks(
        range(len(category_crosstab.columns)),
        category_crosstab.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(category_crosstab.index)),
        category_crosstab.index
    )

    # Add values inside cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(
                j,
                i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color="black",
                fontsize=8
            )

    plt.xlabel("Product Category")
    plt.ylabel("Preferred Category")
    plt.title("Preferred vs Product Category")
    plt.tight_layout()

    plt.savefig(
        output_dir / "preferred_vs_product_heatmap.png",
        dpi=300
    )
    plt.close()

    # 6. Product Views vs Purchase
    plt.figure(figsize=(6, 4))

    labels = ["No Purchase (0)", "Purchase (1)"]
    view_means = view_stats["mean"].reindex([0, 1])

    bars = plt.bar(
        labels,
        view_means.values,
        color=["#F28E2B", "#4E79A7"],
        edgecolor="black",
        linewidth=0.6
    )

    for bar, value in zip(bars, view_means.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.title("Mean Product Views by Purchase Outcome")
    plt.ylabel("Views in Last 30 Days")
    plt.tight_layout()

    plt.savefig(
        output_dir / "views_vs_purchase.png",
        dpi=300
    )
    plt.close()

    print(f"Individual charts saved to: {output_dir.resolve()}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Explore the SmartBuy interactions dataset.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to the input CSV file")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "eda_figures",
        help="Folder for the PNG dashboard and JSON summary",
    )
    parser.add_argument("--no-show", action="store_true", help="Save the dashboard without opening a Matplotlib window")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Dataset overview ===")
    print(f"Observations: {len(df):,}")
    print(f"Attributes: {df.shape[1]}")
    print("\nData types:\n" + df.dtypes.to_string())
    print("\nMissing values:\n" + df.isna().sum().to_string())
    print(f"\nExact duplicate rows: {df.duplicated().sum():,}")

    numeric = df.select_dtypes(include="number")
    print("\n=== Numerical descriptive statistics ===")
    descriptive = numeric.drop(columns=["purchase"], errors="ignore").describe().T
    descriptive = descriptive.rename(columns={"25%": "Q1", "50%": "Median", "75%": "Q3"})
    descriptive.insert(0, "Attribute", descriptive.index)
    print(descriptive.round(2).to_string(index=False))

    if "purchase" in df:
        target_counts = df["purchase"].value_counts().sort_index()
        target_shares = target_counts / len(df)
        target_table = pd.DataFrame({"Count": target_counts, "Share": target_shares})
        target_table.index.name = "purchase"
        print("\nTarget distribution (purchase):\n" + target_table.to_string(float_format=lambda x: f"{x:.1%}"))
    else:
        raise ValueError("The dataset must contain a 'purchase' target column.")

    categorical_cols = ["gender", "income_segment", "preferred_category", "product_category"]
    print("\n=== Categorical distributions ===")
    distributions = {}
    for col in categorical_cols:
        counts = df[col].value_counts(dropna=False)
        distributions[col] = {str(k): int(v) for k, v in counts.items()}
        print(f"\n{col}:\n{counts.to_string()}")

    purchase_rates = df.groupby("purchase").size().div(len(df))
    by_preferred = df.groupby("preferred_category")["purchase"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    by_product = df.groupby("product_category")["purchase"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    price_stats = df.groupby("purchase")["price_rm"].agg(["count", "mean", "median", "std"])
    view_stats = df.groupby("purchase")["product_views_30d"].agg(["count", "mean", "median"])
    category_crosstab = pd.crosstab(df["preferred_category"], df["product_category"])
    category_match = df["preferred_category"].eq(df["product_category"])
    match_summary = df.assign(category_match=category_match).groupby("category_match")["purchase"].agg(["count", "mean"])
    parsed_dates = pd.to_datetime(df["interaction_date"], dayfirst=True, format="mixed", errors="coerce")

    print("\n=== Purchase rate by preferred category ===\n" + by_preferred.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== Purchase rate by product category ===\n" + by_product.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== Price by purchase outcome ===\n" + price_stats.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\n=== Product views by purchase outcome ===\n" + view_stats.to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"\nPreferred/product categories match: {category_match.sum():,}/{len(df):,} ({category_match.mean():.1%})")
    print("\n=== Purchase rate by category match ===\n" + match_summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nParsed interaction dates: {parsed_dates.min().date()} to {parsed_dates.max().date()} (unparsed={parsed_dates.isna().sum()})")

    dashboard = args.out / "eda_dashboard.png"
    plot_dashboard(
        df,
        target_counts,
        by_preferred,
        by_product,
        category_crosstab,
        view_stats,
        dashboard,
        not args.no_show,
    )

    save_individual_charts(
        df,
        target_counts,
        by_preferred,
        by_product,
        category_crosstab,
        view_stats,
        args.out
    )

    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric.describe().round(6).to_dict(),
        "categorical_distributions": distributions,
        "purchase_counts": {str(k): int(v) for k, v in target_counts.items()},
        "purchase_shares": {str(k): float(v) for k, v in purchase_rates.items()},
        "purchase_rates_by_preferred_category": {str(k): float(v) for k, v in by_preferred["mean"].items()},
        "purchase_rates_by_product_category": {str(k): float(v) for k, v in by_product["mean"].items()},
        "category_match_count": int(category_match.sum()),
        "category_match_share": float(category_match.mean()),
        "purchase_rates_by_category_match": {str(k): float(v) for k, v in match_summary["mean"].items()},
        "parsed_interaction_date_min": str(parsed_dates.min().date()),
        "parsed_interaction_date_max": str(parsed_dates.max().date()),
    }
    (args.out / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summary saved to: {(args.out / 'eda_summary.json').resolve()}")


if __name__ == "__main__":
    main()