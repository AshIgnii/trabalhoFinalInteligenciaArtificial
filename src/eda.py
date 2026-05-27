import matplotlib.pyplot as plt
import pandas as pd


def run_eda(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("Análise Exploratória dos Dados")
    print("=" * 60)

    print("\n--- df.info() ---")
    df.info()

    print("\n--- df.describe() ---")
    print(df.describe())

    print("\n--- Distribuição das classes ---")
    class_counts = df["Class"].value_counts()
    fraud_pct = df["Class"].mean() * 100
    print(class_counts)
    print(f"Porcentagem de fraudes: {fraud_pct:.4f}%")

    _plot_class_distribution(class_counts)
    _plot_amount_by_class(df)
    _plot_time_by_class(df)
    _plot_correlation_heatmap(df)


def _plot_class_distribution(class_counts: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Normal (0)", "Fraude (1)"], class_counts.values, color=["steelblue", "crimson"])
    ax.set_yscale("log")
    ax.set_title("Distribuição de Classes (escala log)")
    ax.set_ylabel("Quantidade de transações")
    for i, v in enumerate(class_counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.show()


def _plot_amount_by_class(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df.loc[df["Class"] == 0, "Amount"], bins=60, color="steelblue")
    axes[0].set_title("Amount — Transações Normais")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Frequência")
    axes[0].set_yscale("log")

    axes[1].hist(df.loc[df["Class"] == 1, "Amount"], bins=60, color="crimson")
    axes[1].set_title("Amount — Transações Fraudulentas")
    axes[1].set_xlabel("Amount")
    axes[1].set_ylabel("Frequência")
    plt.tight_layout()
    plt.show()


def _plot_time_by_class(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df.loc[df["Class"] == 0, "Time"], bins=60, color="steelblue")
    axes[0].set_title("Time — Transações Normais")
    axes[0].set_xlabel("Time (segundos desde a primeira transação)")
    axes[0].set_ylabel("Frequência")

    axes[1].hist(df.loc[df["Class"] == 1, "Time"], bins=60, color="crimson")
    axes[1].set_title("Time — Transações Fraudulentas")
    axes[1].set_xlabel("Time (segundos desde a primeira transação)")
    axes[1].set_ylabel("Frequência")
    plt.tight_layout()
    plt.show()


def _plot_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title("Matriz de Correlação")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()
