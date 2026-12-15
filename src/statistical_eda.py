from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
PARQUET_PATH = BASE_DIR / "data" / "processed" / "agro_prices_clean.parquet"


def run_statistical_eda() -> None:
    df = pd.read_parquet(PARQUET_PATH)

    # 1. Robust vs. Classical Summary for top 8 Staple Products
    top_products = (
        df["product_name"]
        .value_counts()
        .head(8)
        .index.tolist()
    )
    df_top = df[df["product_name"].isin(top_products)]

    summary = (
        df_top.groupby("product_name")["retail_avg_price"]
        .agg(
            obs="count",
            mean='mean',
            std='std',
            median='median',
            q25=lambda x: np.percentile(x, 25),
            q75=lambda x: np.percentile(x, 75),
            iqr=lambda x: np.percentile(x, 75) - np.percentile(x, 25),
        )
        .round(2)
    )
    print("1. Classical Vs. Robust price summary:")
    print(summary.to_string())

    # 2. Paired Hypothesis Test: Supermarket vs. Mercado Nuevo
    paired = df.dropna(subset=["price_supermercado", "price_mercado_nuevo"]).copy()
    diff = paired["price_supermercado"] - paired["price_mercado_nuevo"]

    # Non-parametrics Wilcoxon signed-rank test
    w_stat, p_val_w = stats.wilcoxon(paired["price_supermercado"], paired['price_mercado_nuevo'])

    # Boostrap 95% CI for mean price markup
    rng = np.random.default_rng(seed=42)
    boot_means = [
        np.mean(rng.choice(diff.to_numpy(), size=len(diff), replace=True))
        for _ in range(5_000)
    ]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    print("\n 2. Hypothesis test: Supermarket vs. Mercado Nuevo")
    print(f"Paired Observations (same products & date): {len(paired):,}")
    print(f"Mean Mercado Nuevo: RD$${paired['price_mercado_nuevo'].mean():.2f}")
    print(f"Mean Supermercado:  RD${paired['price_supermercado'].mean():.2f}")
    print(f"Mean Markup:       +RD${diff.mean():.2f} (95% Boostrap CI: [RD${ci_low:.2f}, RD${ci_high:.2f}])")
    print(f"Wilcoxon Test -> statistic = {w_stat:,.1f}, p-value = {p_val_w:.6e}")

    # 3. Correlation: Wholesale Price vs. Retail Price
    ws_pairs = df.dropna(subset=["wholesale_price", "retail_avg_price"])
    r_pearson, p_pearson = stats.pearsonr(ws_pairs['wholesale_price'], ws_pairs["retail_avg_price"])
    rho_spearman, p_spearman = stats.spearmanr(ws_pairs['wholesale_price'], ws_pairs['retail_avg_price'])

    print("3. Correlation: Wholesale VS. Retail price:")
    print(f"Matched recods: {len(ws_pairs):,f}")
    print(f"Pearson r:    {r_pearson:.4f} (p = {p_pearson:.2e})")
    print(f"Spearman rho: {rho_spearman:.4f} (p = {p_spearman:.2e})")

if __name__ == "__main__":
    run_statistical_eda()