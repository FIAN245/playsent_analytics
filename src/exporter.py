"""Dataset CSV (UTF-8) and high-resolution PNG visualization exporters with Matplotlib fallback."""

from io import BytesIO
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import THEME_PALETTES


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize curated review columns with masked usernames to UTF-8-SIG CSV bytes (PRD F-25)."""
    export_columns = [
        "masked_user",
        "review_date",
        "app_version",
        "rating",
        "original_review",
        "clean_review",
        "sentiment_label",
    ]
    available_cols = [col for col in export_columns if col in df.columns]
    export_df = df[available_cols].copy()
    return export_df.to_csv(index=False).encode("utf-8-sig")


def _render_plotly_via_matplotlib(fig: go.Figure, theme_mode: str = "light") -> Optional[bytes]:
    """Fallback high-DPI Matplotlib PNG renderer for Plotly figures when Kaleido is unavailable."""
    if not fig.data:
        return None

    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    bg_color = palette["card_bg"]
    text_color = palette["text_primary"]
    grid_color = "#E2E8F0" if theme_mode == "light" else "#263147"
    title_text = fig.layout.title.text or "PlaySent Analytics Chart"

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = grid_color

    fig_mpl, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    fig_mpl.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    trace_types = {trace.type for trace in fig.data}

    try:
        # 1. Donut / Pie Chart
        if "pie" in trace_types:
            trace = fig.data[0]
            labels = list(trace.labels)
            values = list(trace.values)
            colors = list(trace.marker.colors) if trace.marker and trace.marker.colors else None
            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=90,
                counterclock=False,
                pctdistance=0.76,
                wedgeprops=dict(width=0.45, edgecolor=bg_color, linewidth=2),
                textprops=dict(color=text_color, fontsize=10, fontweight="bold"),
            )
            for autotext in autotexts:
                autotext.set_color("#0F172A")
                autotext.set_fontsize(9)
            ax.axis("equal")

        # 2. Vertical or Horizontal Bar Chart
        elif "bar" in trace_types:
            trace = fig.data[0]
            orientation = getattr(trace, "orientation", "v") or "v"
            colors = (
                list(trace.marker.color)
                if isinstance(trace.marker.color, (list, tuple, np.ndarray))
                else trace.marker.color
            )

            if orientation == "h":
                y_vals = list(trace.y)
                x_vals = list(trace.x)
                bars = ax.barh(y_vals, x_vals, color=colors, height=0.65)
                ax.set_xlabel(fig.layout.xaxis.title.text or "", color=text_color, fontsize=10)
                ax.grid(axis="x", color=grid_color, linestyle="--", alpha=0.7)
                ax.set_axisbelow(True)
                for bar in bars:
                    w = bar.get_width()
                    ax.text(
                        w + (max(x_vals) * 0.015 if x_vals else 0.001),
                        bar.get_y() + bar.get_height() / 2,
                        f"{w:.4f}",
                        va="center",
                        ha="left",
                        color=text_color,
                        fontsize=8.5,
                    )
                if x_vals:
                    ax.set_xlim(0, max(x_vals) * 1.18)
            else:
                x_vals = [str(v).replace("★", " Stars") for v in trace.x]
                y_vals = list(trace.y)
                bars = ax.bar(x_vals, y_vals, color=colors, width=0.55)
                ax.set_xlabel(fig.layout.xaxis.title.text or "", color=text_color, fontsize=10)
                ax.set_ylabel(fig.layout.yaxis.title.text or "", color=text_color, fontsize=10)
                ax.grid(axis="y", color=grid_color, linestyle="--", alpha=0.7)
                ax.set_axisbelow(True)
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + (max(y_vals) * 0.02 if y_vals else 0.5),
                        f"{int(h)}",
                        ha="center",
                        va="bottom",
                        color=text_color,
                        fontsize=9,
                        fontweight="bold",
                    )
                if y_vals:
                    ax.set_ylim(0, max(y_vals) * 1.16)

        # 3. Line / Trend Chart
        elif "scatter" in trace_types:
            for trace in fig.data:
                x_vals = [str(x) for x in trace.x]
                y_vals = list(trace.y)
                line_color = trace.line.color if trace.line and trace.line.color else None
                ax.plot(
                    x_vals,
                    y_vals,
                    marker="o",
                    linewidth=2.2,
                    markersize=6,
                    label=trace.name,
                    color=line_color,
                )
            ax.set_xlabel(fig.layout.xaxis.title.text or "", color=text_color, fontsize=10)
            ax.set_ylabel(fig.layout.yaxis.title.text or "", color=text_color, fontsize=10)
            ax.grid(axis="y", color=grid_color, linestyle="--", alpha=0.7)
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            legend = ax.legend(frameon=False, loc="upper left")
            for text in legend.get_texts():
                text.set_color(text_color)

        # 4. Confusion Matrix Heatmap
        elif "heatmap" in trace_types:
            trace = fig.data[0]
            z_matrix = np.array(trace.z, dtype=float)
            x_labels = list(trace.x)
            y_labels = list(trace.y)
            cmap = "Blues" if theme_mode == "light" else "YlGnBu"
            im = ax.imshow(z_matrix, cmap=cmap, aspect="auto")
            ax.set_xticks(np.arange(len(x_labels)))
            ax.set_yticks(np.arange(len(y_labels)))
            ax.set_xticklabels(x_labels)
            ax.set_yticklabels(y_labels)
            ax.set_xlabel("Predicted Sentiment", color=text_color, fontsize=10)
            ax.set_ylabel("Actual Sentiment (Rating Proxy)", color=text_color, fontsize=10)

            threshold = z_matrix.max() / 2.0 if z_matrix.size > 0 else 0
            for i in range(z_matrix.shape[0]):
                for j in range(z_matrix.shape[1]):
                    val = int(z_matrix[i, j])
                    cell_text_color = "#FFFFFF" if z_matrix[i, j] > threshold else "#0F172A"
                    ax.text(
                        j,
                        i,
                        f"{val}",
                        ha="center",
                        va="center",
                        color=cell_text_color,
                        fontsize=12,
                        fontweight="bold",
                    )

        else:
            plt.close(fig_mpl)
            return None

        ax.tick_params(colors=text_color, labelsize=9)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["bottom", "left"]:
            ax.spines[spine].set_color(grid_color)

        ax.set_title(
            title_text.replace("★", " Stars"),
            color=text_color,
            fontsize=13,
            fontweight="bold",
            pad=14,
        )
        fig_mpl.tight_layout()

        buffer = BytesIO()
        fig_mpl.savefig(buffer, format="png", facecolor=bg_color, bbox_inches="tight")
        plt.close(fig_mpl)
        return buffer.getvalue()
    except Exception:
        plt.close(fig_mpl)
        return None


def figure_to_png_bytes(
    fig: go.Figure, theme_mode: str = "light", width: int = 1100, height: int = 520
) -> Optional[bytes]:
    """Render a Plotly figure to high-resolution PNG bytes (Kaleido primary, Matplotlib fallback)."""
    try:
        return fig.to_image(format="png", width=width, height=height, scale=2)
    except Exception:
        return _render_plotly_via_matplotlib(fig, theme_mode=theme_mode)