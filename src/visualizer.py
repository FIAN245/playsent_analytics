"""Theme-synchronized Plotly visualizations, keyword extractors, and WordCloud generators."""

from io import BytesIO
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

from src.config import THEME_PALETTES, TFIDF_NGRAM_RANGE


def _apply_common_layout(fig: go.Figure, title: str, theme_mode: str) -> go.Figure:
    """Apply explicit axis, legend, and title colors across Light and Dark modes."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    text_color = palette["text_primary"]
    grid_color = "#E2E8F0" if theme_mode == "light" else "#1E293B"

    fig.update_layout(
        template=palette["plotly_template"],
        title=dict(text=title, font=dict(size=16, color=text_color)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color),
        margin=dict(l=24, r=24, t=56, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=text_color),
            title=dict(font=dict(color=text_color)),
        ),
    )
    fig.update_xaxes(
        tickfont=dict(color=text_color),
        title_font=dict(color=text_color),
        gridcolor=grid_color,
        zerolinecolor=grid_color,
    )
    fig.update_yaxes(
        tickfont=dict(color=text_color),
        title_font=dict(color=text_color),
        gridcolor=grid_color,
        zerolinecolor=grid_color,
    )
    return fig


def build_sentiment_donut(df: pd.DataFrame, theme_mode: str) -> go.Figure:
    """Build an interactive Donut Chart of sentiment proportions (PRD F-14)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    color_map = {
        "Positive": palette["positive"],
        "Neutral": palette["neutral"],
        "Negative": palette["negative"],
    }

    order = ["Positive", "Neutral", "Negative"]
    counts = df["sentiment_label"].value_counts().reindex(order).dropna().reset_index()
    counts.columns = ["Sentiment", "Count"]

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        hole=0.55,
        color="Sentiment",
        color_discrete_map=color_map,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        textfont=dict(color="#0F172A", size=12),
        hovertemplate="<b>%{label}</b><br>Reviews: %{value}<br>Share: %{percent}<extra></extra>",
    )
    return _apply_common_layout(fig, "Sentiment Proportion Distribution", theme_mode)


def build_sentiment_trend(df: pd.DataFrame, theme_mode: str) -> go.Figure:
    """Build a Time-Series Sentiment Trend chart grouped by review date (PRD F-15)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    color_map = {
        "Positive": palette["positive"],
        "Neutral": palette["neutral"],
        "Negative": palette["negative"],
    }

    trend_df = (
        df.groupby(["review_date", "sentiment_label"])
        .size()
        .reset_index(name="Review Count")
        .sort_values("review_date")
    )

    fig = px.line(
        trend_df,
        x="review_date",
        y="Review Count",
        color="sentiment_label",
        markers=True,
        color_discrete_map=color_map,
        labels={"review_date": "Review Date (WIB)", "sentiment_label": "Sentiment"},
    )
    fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
    fig = _apply_common_layout(fig, "Daily Sentiment Trend Over Time", theme_mode)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(rangemode="tozero")
    return fig


def build_rating_distribution(df: pd.DataFrame, theme_mode: str) -> go.Figure:
    """Build a 1-to-5 Star Rating Distribution bar chart (PRD F-16)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    star_colors = {
        1: palette["negative"],
        2: palette["negative"],
        3: palette["neutral"],
        4: palette["positive"],
        5: palette["positive"],
    }

    rating_counts = df["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    plot_df = pd.DataFrame(
        {
            "Star Rating": [f"{star}★" for star in rating_counts.index],
            "Reviews": rating_counts.values,
            "Color": [star_colors[star] for star in rating_counts.index],
        }
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["Star Rating"],
                y=plot_df["Reviews"],
                marker_color=plot_df["Color"],
                text=plot_df["Reviews"],
                textposition="outside",
                textfont=dict(color=palette["text_primary"]),
                hovertemplate="Rating: <b>%{x}</b><br>Total Reviews: <b>%{y}</b><extra></extra>",
            )
        ]
    )
    fig = _apply_common_layout(fig, "Star Rating Distribution (1★ – 5★)", theme_mode)
    fig.update_xaxes(title_text="Star Rating", showgrid=False)
    fig.update_yaxes(title_text="Number of Reviews", rangemode="tozero")
    return fig


def build_top_keywords_charts(
    df: pd.DataFrame, theme_mode: str, top_n: int = 10
) -> Tuple[Optional[go.Figure], Optional[go.Figure]]:
    """Extract top N prominent keywords/phrases per class using mean TF-IDF scores (PRD F-17 & 8.2)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])

    def _build_single_class_bar(
        subset_texts: pd.Series, title: str, bar_color: str
    ) -> Optional[go.Figure]:
        valid_texts = subset_texts.dropna()
        valid_texts = valid_texts[valid_texts.str.strip() != ""]
        if len(valid_texts) < 2:
            return None

        try:
            vectorizer = TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(valid_texts)
            mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
            feature_names = vectorizer.get_feature_names_out()

            top_indices = mean_scores.argsort()[::-1][:top_n]
            kw_df = pd.DataFrame(
                {
                    "Keyword / Phrase": feature_names[top_indices][::-1],
                    "Mean TF-IDF Score": np.round(mean_scores[top_indices][::-1], 4),
                }
            )

            fig = go.Figure(
                data=[
                    go.Bar(
                        x=kw_df["Mean TF-IDF Score"],
                        y=kw_df["Keyword / Phrase"],
                        orientation="h",
                        marker_color=bar_color,
                        text=kw_df["Mean TF-IDF Score"],
                        textposition="auto",
                        textfont=dict(color=palette["text_primary"]),
                        hovertemplate="Term: <b>%{y}</b><br>Mean TF-IDF: <b>%{x}</b><extra></extra>",
                    )
                ]
            )
            fig = _apply_common_layout(fig, title, theme_mode)
            fig.update_xaxes(title_text="Mean TF-IDF Weight")
            fig.update_yaxes(title_text="", showgrid=False)
            return fig
        except ValueError:
            return None

    neg_texts = df[df["sentiment_label"] == "Negative"]["clean_review"]
    pos_texts = df[df["sentiment_label"] == "Positive"]["clean_review"]

    fig_negative = _build_single_class_bar(
        neg_texts,
        f"Top {top_n} Prominent Terms in Negative Reviews",
        palette["negative"],
    )
    fig_positive = _build_single_class_bar(
        pos_texts,
        f"Top {top_n} Prominent Terms in Positive Reviews",
        palette["positive"],
    )
    return fig_negative, fig_positive


def generate_wordcloud_image(
    df: pd.DataFrame, sentiment: str, theme_mode: str
) -> Optional[bytes]:
    """Render a theme-matched WordCloud PNG buffer for Positive or Negative reviews (PRD F-18)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    subset = df[df["sentiment_label"] == sentiment]["clean_review"].dropna()
    combined_text = " ".join(subset.tolist()).strip()

    if len(combined_text.split()) < 3:
        return None

    colormap = "YlGn" if sentiment == "Positive" else "OrRd"
    wc = WordCloud(
        width=900,
        height=450,
        background_color=palette["wordcloud_bg"],
        colormap=colormap,
        max_words=120,
        collocations=True,
        random_state=42,
    ).generate(combined_text)

    img = wc.to_image()
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def build_confusion_matrix_figure(
    cm: np.ndarray, labels: List[str], theme_mode: str
) -> go.Figure:
    """Build an annotated Confusion Matrix heatmap with explicit class labels (PRD F-19)."""
    colorscale = "Blues" if theme_mode == "light" else "Teal"

    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=colorscale,
        labels=dict(x="Predicted Sentiment", y="Actual Sentiment (Rating Proxy)", color="Samples"),
    )
    fig.update_traces(textfont=dict(size=15))
    fig = _apply_common_layout(fig, "Test Set Confusion Matrix", theme_mode)
    fig.update_xaxes(side="bottom", showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(coloraxis_showscale=False)
    return fig