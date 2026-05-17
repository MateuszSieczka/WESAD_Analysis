"""Chart generation functions for the WESAD report.

All functions save a PNG to `report/figures/` and return its Path.
Import these functions from generate_charts.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"


def save_figure(name: str) -> Path:
    """Save the current matplotlib figure to the figures directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def chart_head_to_head(head_to_head: pd.DataFrame) -> Path:
    """Bar chart: best fuzzy vs best ML F1-macro per feature-set size."""
    n_attrs = head_to_head["n_attrs"].astype(str).tolist()
    x = np.arange(len(n_attrs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width / 2, head_to_head["fuzzy_f1_macro"], width, label="Fuzzy (best)", color="#4c78a8")
    ax.bar(x + width / 2, head_to_head["ml_f1_macro"], width, label="ML (best)", color="#e45756")

    for index, value in enumerate(head_to_head["fuzzy_f1_macro"]):
        ax.text(index - width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for index, value in enumerate(head_to_head["ml_f1_macro"]):
        ax.text(index + width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} cech" for n in n_attrs])
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 0.85)
    ax.set_title("Najlepszy model fuzzy vs najlepszy model ML (Macro F1)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    return save_figure("01_head_to_head_f1.png")


def chart_accuracy_vs_features(fuzzy_summary: pd.DataFrame, ml_summary: pd.DataFrame) -> Path:
    """Line chart: best accuracy as a function of feature-set size for each family."""
    fuzzy_best = fuzzy_summary.groupby("n_attrs")["accuracy"].max()
    ml_best = ml_summary.groupby("n_attrs")["accuracy"].max()

    fig, ax = plt.subplots(figsize=(7, 4.2))

    # Kolory przypisane do zmiennych, aby użyć ich też w tekście (opcjonalnie dla lepszej czytelności)
    color_fuzzy = "#4c78a8"
    color_ml = "#e45756"

    ax.plot(fuzzy_best.index, fuzzy_best.values, marker="o", label="Fuzzy (najlepszy)", color=color_fuzzy)
    ax.plot(ml_best.index, ml_best.values, marker="s", label="ML (najlepszy)", color=color_ml)

    # Dynamiczne rozmieszczanie etykiet
    for x_value in fuzzy_best.index:
        y_fuzzy = fuzzy_best.loc[x_value]
        y_ml = ml_best.loc[x_value]

        # Obliczamy przesunięcie i orientację pionową (va - verticalalignment)
        offset = 0.015

        if y_fuzzy >= y_ml:
            # Fuzzy jest wyżej -> etykieta Fuzzy na górze, ML na dole
            ax.text(x_value, y_fuzzy + offset, f"{y_fuzzy:.3f}", ha="center", va="bottom", fontsize=8)
            ax.text(x_value, y_ml - offset, f"{y_ml:.3f}", ha="center", va="top", fontsize=8)
        else:
            # ML jest wyżej -> etykieta ML na górze, Fuzzy na dole
            ax.text(x_value, y_ml + offset, f"{y_ml:.3f}", ha="center", va="bottom", fontsize=8)
            ax.text(x_value, y_fuzzy - offset, f"{y_fuzzy:.3f}", ha="center", va="top", fontsize=8)

    ax.set_xticks([3, 5, 8])
    ax.set_xlabel("Liczba cech")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.4, 0.85)
    ax.set_title("Wpływ liczby cech na trafność klasyfikacji")
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend()

    return save_figure("02_accuracy_vs_features.png")


def chart_mf_type_effect_separated(fuzzy_summary: pd.DataFrame) -> list[Path]:
    """Tworzy trzy osobne wykresy dla Macro F1 z podziałem na liczbę cech."""
    n_attrs_list = sorted(fuzzy_summary["n_attrs"].unique())
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    saved_paths = []

    for n_attr in n_attrs_list:
        subset = fuzzy_summary[fuzzy_summary["n_attrs"] == n_attr]
        pivot = subset.groupby(["mf_type", "n_mf"])["f1_macro"].mean().unstack("n_mf")
        mf_types = pivot.index.tolist()
        n_mf_values = pivot.columns.tolist()

        x = np.arange(len(mf_types))
        width = 0.25

        # Nieco szerszy wykres z miejscem na legendę po prawej
        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        for index, n_mf in enumerate(n_mf_values):
            offset = (index - (len(n_mf_values) - 1) / 2) * width
            values = pivot[n_mf].values

            ax.bar(x + offset, values, width, label=f"{n_mf} MF", color=colors[index % len(colors)])

            for x_index, y_value in enumerate(values):
                if pd.notna(y_value):
                    ax.text(x_index + offset, y_value + 0.005, f"{y_value:.3f}", ha="center", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(mf_types)
        ax.set_title(f"Macro F1 - Zestaw {n_attr} cech")
        ax.set_ylabel("Średni Macro F1")
        ax.set_ylim(0, 0.75)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        # Legenda wyciągnięta poza wykres, żeby nie zasłaniała słupków
        ax.legend(title="Liczba MF", loc="upper left", bbox_to_anchor=(1, 1))

        plt.tight_layout()
        path = save_figure(f"03a_mf_effect_{n_attr}attrs.png")
        saved_paths.append(path)
        plt.close(fig)  # Zamknięcie figury zwalnia pamięć

    return saved_paths


def chart_fallback_rate_separated(fuzzy_summary: pd.DataFrame) -> list[Path]:
    """Tworzy trzy osobne wykresy dla wskaźnika Fallback Rate."""
    n_attrs_list = sorted(fuzzy_summary["n_attrs"].unique())
    # Używamy nieco innych kolorów (odcienie czerwieni/szarości), żeby wizualnie
    # odróżnić wykresy "błędów" od wykresów "wyników F1"
    colors = ["#e45756", "#72b7b2", "#9c755f"]
    saved_paths = []

    for n_attr in n_attrs_list:
        subset = fuzzy_summary[fuzzy_summary["n_attrs"] == n_attr]
        pivot = subset.groupby(["mf_type", "n_mf"])["fallback_rate"].mean().unstack("n_mf")
        mf_types = pivot.index.tolist()
        n_mf_values = pivot.columns.tolist()

        x = np.arange(len(mf_types))
        width = 0.25

        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        for index, n_mf in enumerate(n_mf_values):
            offset = (index - (len(n_mf_values) - 1) / 2) * width
            values = pivot[n_mf].values

            ax.bar(x + offset, values, width, label=f"{n_mf} MF", color=colors[index % len(colors)])

            for x_index, y_value in enumerate(values):
                # Wyświetlamy tekst tylko tam, gdzie wskaźnik jest większy od zera (dla czytelności)
                # i unikamy wyświetlania '0.000' nad pustymi miejscami
                if pd.notna(y_value) and y_value > 0.001:
                    ax.text(x_index + offset, y_value + 0.005, f"{y_value:.3f}", ha="center", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(mf_types)
        ax.set_title(f"Wskaźnik Fallback Rate - Zestaw {n_attr} cech")
        ax.set_ylabel("Odsetek klasyfikacji centroidem")
        # Ustawiamy sztywny limit na 0.40, żeby wszystkie 3 wykresy miały tę samą skalę!
        ax.set_ylim(0, 0.40)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(title="Liczba MF", loc="upper left", bbox_to_anchor=(1, 1))

        plt.tight_layout()
        path = save_figure(f"03b_fallback_rate_{n_attr}attrs.png")
        saved_paths.append(path)
        plt.close(fig)

    return saved_paths


def chart_mf_type_effect(fuzzy_summary: pd.DataFrame) -> Path:
    """Grouped bar chart: mean macro F1 of fuzzy configurations by MF type and MF count."""
    pivot = fuzzy_summary.groupby(["mf_type", "n_mf"])["f1_macro"].mean().unstack("n_mf")
    mf_types = pivot.index.tolist()
    n_mf_values = pivot.columns.tolist()

    x = np.arange(len(mf_types))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    for index, n_mf in enumerate(n_mf_values):
        offset = (index - (len(n_mf_values) - 1) / 2) * width
        values = pivot[n_mf].values
        ax.bar(x + offset, values, width, label=f"{n_mf} MF", color=colors[index % len(colors)])
        for x_index, y_value in enumerate(values):
            ax.text(x_index + offset, y_value + 0.005, f"{y_value:.3f}", ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(mf_types)
    ax.set_ylabel("Średni Macro F1 (uśredniony po zestawach cech)")
    ax.set_title("Wpływ typu i liczby funkcji przynależności na wyniki fuzzy")
    ax.set_ylim(0, 0.65)
    ax.legend(title="Liczba MF")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    return save_figure("03_mf_type_effect.png")


def chart_per_class_f1(
    head_to_head: pd.DataFrame,
    fuzzy_summary: pd.DataFrame,
    ml_summary: pd.DataFrame,
) -> Path:
    """Compare per-class F1 of the best fuzzy and ML config for the 8-feature set."""
    row_8 = head_to_head[head_to_head["n_attrs"] == 8].iloc[0]
    fuzzy_row = fuzzy_summary[fuzzy_summary["config_id"] == row_8["fuzzy_config_id"]].iloc[0]
    ml_row = ml_summary[ml_summary["config_id"] == row_8["ml_config_id"]].iloc[0]

    classes = ["baseline", "stress", "amusement"]
    fuzzy_values = [fuzzy_row[f"f1_{c}"] for c in classes]
    ml_values = [ml_row[f"f1_{c}"] for c in classes]

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width / 2, fuzzy_values, width, label=f"Fuzzy ({row_8['fuzzy_config_id']})", color="#4c78a8")
    ax.bar(x + width / 2, ml_values, width, label=f"ML ({row_8['ml_config_id']})", color="#e45756")

    for index, value in enumerate(fuzzy_values):
        ax.text(index - width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for index, value in enumerate(ml_values):
        ax.text(index + width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("F1 dla klasy")
    ax.set_ylim(0, 0.95)
    ax.set_title("F1 per klasa dla najlepszych modeli (8 cech)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    return save_figure("04_per_class_f1.png")


def chart_per_subject_delta(deltas: pd.DataFrame) -> Path:
    """Per-subject ML-minus-fuzzy delta in accuracy for the 8-feature pair."""
    deltas_8 = deltas[deltas["n_attrs"] == 8].sort_values("test_subject_id")
    subjects = deltas_8["test_subject_id"].astype(str).tolist()
    delta_values = deltas_8["delta_accuracy_ml_minus_fuzzy"].values

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#54a24b" if value >= 0 else "#e45756" for value in delta_values]
    ax.bar(subjects, delta_values, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Subject ID")
    ax.set_ylabel("Delta accuracy (ML \u2212 fuzzy)")
    ax.set_title("R\u00f3\u017cnica accuracy per subject (ML logistic regression \u2212 fuzzy gaussmf, 8 cech)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    return save_figure("05_per_subject_delta.png")


def chart_speed_vs_quality(fuzzy_summary: pd.DataFrame, ml_summary: pd.DataFrame) -> Path:
    """Scatter plot: time per window vs macro F1 for every configuration."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(
        fuzzy_summary["time_ms"], fuzzy_summary["f1_macro"],
        color="#4c78a8", label="Fuzzy", alpha=0.8, s=60,
    )
    ax.scatter(
        ml_summary["time_ms"], ml_summary["f1_macro"],
        color="#e45756", label="ML", alpha=0.8, s=60, marker="s",
    )

    for _, row in ml_summary.iterrows():
        ax.annotate(
            row["model"][:3], (row["time_ms"], row["f1_macro"]),
            fontsize=7, xytext=(4, 2), textcoords="offset points",
        )

    ax.set_xlabel("Czas predykcji na okno [ms]")
    ax.set_ylabel("Macro F1")
    ax.set_title("Jako\u015b\u0107 vs koszt obliczeniowy")
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend()
    return save_figure("06_speed_vs_quality.png")


def chart_confusion_matrix(
    confusion_df: pd.DataFrame,
    config_id: str,
    title: str,
    filename: str,
) -> Path:
    """Heatmap of the overall confusion matrix for one configuration."""
    overall = confusion_df[
        (confusion_df["config_id"] == config_id) & (confusion_df["scope"] == "overall")
    ]
    classes = ["baseline", "stress", "amusement"]
    matrix = np.zeros((3, 3))
    for _, row in overall.iterrows():
        true_index = classes.index(row["true_label"])
        pred_index = classes.index(row["predicted_label"])
        matrix[true_index, pred_index] = row["count"]

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predykcja")
    ax.set_ylabel("Prawdziwa klasa")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    for i in range(3):
        for j in range(3):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color=color, fontsize=10)
    return save_figure(filename)


def chart_ga_class_suppression(ga_summary: pd.DataFrame) -> Path:
    """Grouped bar chart: Średnia waga reguły dla danej klasy w rozbiciu na zestawy cech."""

    # Filtrujemy tylko dla gaussmf
    df_gauss = ga_summary[ga_summary["mf_type"] == "gaussmf"].copy()

    # Agregujemy średnią z optymalizowanych wag
    pivot = df_gauss.groupby(["n_attrs", "rule_output"])["mean_optimized_weight"].mean().unstack("rule_output")

    # Upewniamy się o kolejności kolumn
    classes = ["baseline", "stress", "amusement"]
    pivot = pivot[classes]
    n_attrs_values = pivot.index.tolist()

    x = np.arange(len(n_attrs_values))
    width = 0.25
    colors = ["#4c78a8", "#e45756", "#54a24b"]  # baseline, stress, amusement

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for index, cls in enumerate(classes):
        offset = (index - (len(classes) - 1) / 2) * width
        values = pivot[cls].values
        ax.bar(x + offset, values, width, label=f"Reguły klasy: {cls}", color=colors[index])

        # Etykiety tekstowe
        for x_index, y_value in enumerate(values):
            if pd.notna(y_value):
                ax.text(x_index + offset, y_value + 0.01, f"{y_value:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} cech" for n in n_attrs_values])
    ax.set_ylabel("Średnia zoptymalizowana waga reguły")
    ax.set_ylim(0, 0.8)
    ax.set_title("Średnia waga reguł w zależności od klasy i liczby cech (rodzina gaussfm)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    return save_figure("09a_ga_class_suppression.png")


def chart_ga_weights_separated(ga_summary: pd.DataFrame) -> list[Path]:
    """Tworzy trzy osobne poziome wykresy dla topowych konfiguracji (3, 5, 8 cech)."""

    top_configs = [
        "fuzzy_gaussmf_3mf_3attrs",
        "fuzzy_gaussmf_5mf_5attrs",
        "fuzzy_gaussmf_5mf_8attrs"
    ]

    color_map = {
        "baseline": "#4c78a8",
        "stress": "#e45756",
        "amusement": "#54a24b"
    }

    saved_paths = []

    for config in top_configs:
        df_config = ga_summary[ga_summary["config_id"] == config].copy()

        if df_config.empty:
            continue

        # Sortowanie po wadze
        df_config = df_config.sort_values(by="mean_optimized_weight", ascending=True)

        means = df_config["mean_optimized_weight"].values
        stds = df_config["std_optimized_weight"].values
        classes = df_config["rule_output"].tolist()

        y_pos = np.arange(len(means))
        y_labels = [f"R{int(r_id)}" for r_id in df_config["rule_id"]]

        bar_colors = [color_map.get(cls, "gray") for cls in classes]

        fig, ax = plt.subplots(figsize=(6.5, 5))

        ax.barh(y_pos, means, xerr=stds, align='center', color=bar_colors, alpha=0.8, capsize=3)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=8)

        n_attrs = df_config["n_attrs"].iloc[0]
        ax.set_title(f"Konfiguracja: {n_attrs} cechy")
        ax.axvline(x=1.0, color='black', linestyle='--', alpha=0.3)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

        ax.set_xlabel("Zoptymalizowana waga reguły (Średnia ± Std)")
        ax.set_ylabel("ID Reguły (posortowane po wadze)")

        legend_elements = [
            Patch(facecolor=color_map["baseline"], label='Reguła: Baseline'),
            Patch(facecolor=color_map["stress"], label='Reguła: Stress'),
            Patch(facecolor=color_map["amusement"], label='Reguła: Amusement')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

        plt.tight_layout()
        path = save_figure(f"11_ga_weights_detailed_{n_attrs}attrs.png")
        saved_paths.append(path)
        plt.close(fig)

    return saved_paths


def chart_wilcoxon_test(deltas: pd.DataFrame) -> Path:
    """Boxplot różnic wyników ML vs Fuzzy na foldach, z wynikami testu Wilcoxona."""
    import scipy.stats as stats  # Lokalny import tylko dla testu

    n_attrs_list = sorted(deltas["n_attrs"].unique())

    data_to_plot = []
    labels = []
    p_values = []

    for n_attr in n_attrs_list:
        # Analizujemy różnice dla poszczególnych ilości cech
        subset = deltas[deltas["n_attrs"] == n_attr]["delta_f1_macro_ml_minus_fuzzy"].dropna()
        data_to_plot.append(subset.values)
        labels.append(f"{n_attr} cech")

        # Obliczenie testu Wilcoxona dla par
        if len(subset) > 0:
            res = stats.wilcoxon(subset)
            p_values.append(res.pvalue)
        else:
            p_values.append(float('nan'))

    fig, ax = plt.subplots(figsize=(7, 5))

    # Wykres pudełkowy (boxplot)
    bp = ax.boxplot(data_to_plot, patch_artist=True, labels=labels, zorder=1)

    # Kolorowanie pudełek
    for box in bp['boxes']:
        box.set_facecolor('#cce5df')
        box.set_alpha(0.7)

    # Naniesienie punktów na pudełka (żeby widzieć rozrzut każdego z 15 badanych)
    for i, data in enumerate(data_to_plot):
        x = np.random.normal(i + 1, 0.04, size=len(data))
        ax.scatter(x, data, color='#4c78a8', alpha=0.7, s=20, zorder=2)

        # Wypisanie wyliczonego na żywo p-value nad wykresem
        y_max = max(data) if len(data) > 0 else 0
        ax.text(i + 1, y_max + 0.01, f"p = {p_values[i]:.4f}", ha='center', fontsize=9, fontweight='bold')

    # Czerwona, przerywana linia - próg różnicy = 0
    ax.axhline(0, color='#e45756', linestyle='--', linewidth=1.5, zorder=0)

    ax.set_title("Rozkład różnic Macro F1 (ML - Fuzzy) per badany\n(wraz z p-value z testu statystycznego Wilcoxona)")
    ax.set_ylabel("Delta Macro F1 (Wartości > 0 faworyzują ML)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Wykorzystuje istniejącą w module funkcję
    return save_figure("10_wilcoxon_deltas.png")