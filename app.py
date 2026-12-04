"""PlaySent Analytics - Main Streamlit Application Entry Point."""

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.config import (
    ADVANCED_MODE_MAX_REVIEWS,
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_ADVANCED_COUNT,
    DEFAULT_SIMPLE_COUNT,
    SIMPLE_MODE_MAX_REVIEWS,
    THEME_PALETTES,
)
from src.exporter import dataframe_to_csv_bytes, figure_to_png_bytes
from src.model import predict_single_text, train_sentiment_model
from src.preprocessor import preprocess_reviews_dataframe
from src.scraper import extract_package_id, fetch_app_metadata, scrape_playstore_reviews
from src.theme import inject_custom_theme
from src.visualizer import (
    build_confusion_matrix_figure,
    build_rating_distribution,
    build_sentiment_donut,
    build_sentiment_trend,
    build_top_keywords_charts,
    generate_wordcloud_image,
)

# Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="PlaySent Analytics | Play Store Sentiment Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize required session_state keys cleanly."""
    defaults: Dict[str, Any] = {
        "theme_mode": "light",
        "app_metadata": None,
        "processed_df": None,
        "model_artifacts": None,
        "last_query_signature": None,
        "last_include_neutral": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_png_download_button(
    fig: Any, filename: str, key: str, theme_mode: str = "light"
) -> None:
    """Render a PNG download button for a Plotly figure with automatic fallback renderer."""
    png_bytes = figure_to_png_bytes(fig, theme_mode=theme_mode)
    if png_bytes is not None:
        st.download_button(
            label="Download Chart (.png)",
            data=png_bytes,
            file_name=filename,
            mime="image/png",
            key=key,
            use_container_width=True,
        )
    else:
        st.caption("PNG server export unavailable; use the camera icon on the chart toolbar.")

def render_app_profile_card(metadata: Dict[str, Any]) -> None:
    """Render the Application Profile Card with safe HTML escaping (PRD F-04)."""
    title = html.escape(str(metadata.get("title", "Unknown Application")))
    developer = html.escape(str(metadata.get("developer", "Unknown Developer")))
    genre = html.escape(str(metadata.get("genre", "General")))
    app_id = html.escape(str(metadata.get("app_id", "")))
    installs = html.escape(str(metadata.get("installs", "N/A")))
    score = metadata.get("score")
    score_display = f"{score:.2f} ★" if isinstance(score, (int, float)) else "N/A"
    ratings_total = metadata.get("ratings")
    ratings_display = f"{ratings_total:,}" if isinstance(ratings_total, int) else "N/A"
    icon_url = html.escape(str(metadata.get("icon", "")))

    icon_html = (
        f'<img src="{icon_url}" alt="App Icon" class="ps-app-icon" />'
        if icon_url
        else ""
    )

    card_html = f"""
    <div class="ps-profile-card">
        {icon_html}
        <div>
            <div class="ps-app-title">{title}</div>
            <div class="ps-app-meta">{developer} • {genre} • <code>{app_id}</code></div>
            <div class="ps-badge-row">
                <span class="ps-badge">Global Rating: {score_display}</span>
                <span class="ps-badge">Total Ratings: {ratings_display}</span>
                <span class="ps-badge">Installs: {installs}</span>
            </div>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_kpi_cards(
    filtered_df: pd.DataFrame, model_artifacts: Dict[str, Any], theme_mode: str
) -> None:
    """Render four animated KPI summary cards (PRD F-13)."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    total_reviews = len(filtered_df)
    pos_count = int((filtered_df["sentiment_label"] == "Positive").sum())
    neg_count = int((filtered_df["sentiment_label"] == "Negative").sum())

    pos_pct = (pos_count / total_reviews * 100) if total_reviews > 0 else 0.0
    neg_pct = (neg_count / total_reviews * 100) if total_reviews > 0 else 0.0

    is_trained = model_artifacts.get("is_trained", False)
    acc_display = (
        f"{model_artifacts['accuracy'] * 100:.1f}%"
        if is_trained
        else "N/A"
    )
    acc_sub = (
        f"Test set: {model_artifacts.get('test_size', 0)} reviews"
        if is_trained
        else "Insufficient class balance"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Filtered Reviews</div>
                <div class="ps-kpi-value">{total_reviews:,}</div>
                <div class="ps-kpi-sub">Active dataset in view</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Positive Sentiment</div>
                <div class="ps-kpi-value" style="color: {palette['positive']};">{pos_pct:.1f}%</div>
                <div class="ps-kpi-sub">{pos_count:,} reviews (4★ – 5★)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Negative Sentiment</div>
                <div class="ps-kpi-value" style="color: {palette['negative']};">{neg_pct:.1f}%</div>
                <div class="ps-kpi-sub">{neg_count:,} reviews (1★ – 2★)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Naive Bayes Accuracy</div>
                <div class="ps-kpi-value" style="color: {palette['accent_primary']};">{acc_display}</div>
                <div class="ps-kpi-sub">{acc_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Main execution flow for PlaySent Analytics."""
    init_session_state()

    # --- SIDEBAR: THEME, INPUTS, VALIDATION GUARDS & EXPLORATION FILTERS ---
    with st.sidebar:
        st.markdown("### Appearance")
        is_dark = st.toggle(
            "Dark Mode",
            value=(st.session_state["theme_mode"] == "dark"),
            help="Switch between Light Mode and Dark Mode across UI and charts.",
        )
        st.session_state["theme_mode"] = "dark" if is_dark else "light"
        theme_mode = st.session_state["theme_mode"]

        # Inject active theme CSS immediately
        inject_custom_theme(theme_mode)

        st.divider()
        st.markdown("### Data Acquisition")

        raw_url_input = st.text_input(
            "Google Play Store URL or Package ID",
            placeholder="https://play.google.com/store/apps/details?id=com.shopee.id",
            help="Paste a full Play Store app URL or direct Android package ID (e.g., com.gojek.app).",
        )

        selected_mode = st.radio(
            "Scraping Mode",
            options=["Simple Mode", "Advanced Mode"],
            horizontal=True,
            help="Simple Mode: up to 50 reviews for quick demos. Advanced Mode: up to 1,000 reviews.",
        )

        active_max_limit = (
            SIMPLE_MODE_MAX_REVIEWS
            if selected_mode == "Simple Mode"
            else ADVANCED_MODE_MAX_REVIEWS
        )
        default_count = (
            DEFAULT_SIMPLE_COUNT
            if selected_mode == "Simple Mode"
            else DEFAULT_ADVANCED_COUNT
        )

        review_count = st.number_input(
            f"Number of Reviews (Max {active_max_limit:,})",
            min_value=1,
            max_value=5000,
            value=default_count,
            step=1,
            help=f"Type any integer between 1 and {active_max_limit:,}.",
        )

        # Real-time Custom Numeric Input Guard (PRD Section 4.1)
        is_count_valid = True
        if review_count < 1:
            is_count_valid = False
            st.warning("Minimum number of reviews is 1.")
        elif selected_mode == "Simple Mode" and review_count > SIMPLE_MODE_MAX_REVIEWS:
            is_count_valid = False
            st.warning(
                f"Simple Mode supports a maximum of {SIMPLE_MODE_MAX_REVIEWS} reviews. "
                "Reduce the number of reviews to <= 50 or switch to Advanced Mode."
            )
        elif selected_mode == "Advanced Mode" and review_count > ADVANCED_MODE_MAX_REVIEWS:
            is_count_valid = False
            st.warning(
                f"Advanced Mode supports a maximum of {ADVANCED_MODE_MAX_REVIEWS:,} reviews "
                "to ensure fast processing and server memory stability."
            )

        analyze_clicked = st.button(
            "Analyze Reviews",
            type="primary",
            disabled=(not is_count_valid),
            use_container_width=True,
        )

    # --- EXECUTE SCRAPING & ML PIPELINE ON BUTTON CLICK ---
    if analyze_clicked:
        is_url_valid, package_id, url_error = extract_package_id(raw_url_input)
        if not is_url_valid:
            st.error(url_error)
        else:
            query_signature = (package_id, int(review_count))
            if st.session_state["last_query_signature"] != query_signature:
                st.session_state["app_metadata"] = None
                st.session_state["processed_df"] = None
                st.session_state["model_artifacts"] = None

            with st.status("Running PlaySent Analytics Pipeline...", expanded=True) as status:
                st.write("1. Fetching application profile metadata...")
                meta_ok, metadata, meta_error = fetch_app_metadata(package_id)
                if not meta_ok:
                    status.update(label="Metadata retrieval failed", state="error", expanded=True)
                    st.error(meta_error)
                    st.stop()

                st.write(f"2. Scraping up to {int(review_count):,} newest Indonesian reviews...")
                try:
                    raw_df = scrape_playstore_reviews(package_id, int(review_count))
                except Exception as exc:
                    status.update(label="Review scraping failed", state="error", expanded=True)
                    st.error(f"Error while scraping reviews from Google Play Store: {exc}")
                    st.stop()

                if raw_df.empty:
                    status.update(label="No reviews found", state="error", expanded=True)
                    st.warning(
                        "No Indonesian reviews were returned for this application. "
                        "Try another app with public Indonesian reviews."
                    )
                    st.stop()

                st.write("3. Cleaning review text & assigning rating proxy labels...")
                processed_df = preprocess_reviews_dataframe(raw_df)
                if processed_df.empty:
                    status.update(label="Preprocessing yielded empty dataset", state="error", expanded=True)
                    st.warning(
                        "Retrieved reviews contained no valid Indonesian keywords after text cleaning."
                    )
                    st.stop()

                st.write("4. Training leakage-free TF-IDF + Multinomial Naive Bayes model...")
                model_artifacts = train_sentiment_model(processed_df, include_neutral=True)

                st.session_state["app_metadata"] = metadata
                st.session_state["processed_df"] = processed_df
                st.session_state["model_artifacts"] = model_artifacts
                st.session_state["last_query_signature"] = query_signature
                st.session_state["last_include_neutral"] = True

                status.update(
                    label=f"Analysis complete! Loaded {len(processed_df):,} valid reviews.",
                    state="complete",
                    expanded=False,
                )
            st.toast(f"Analyzed {len(processed_df):,} reviews for {metadata.get('title')}!", icon="✅")

    # --- MAIN WORKSPACE HEADER ---
    st.markdown(
        f"""
        <div class="ps-hero">
            <div class="ps-hero-title"> {html.escape(APP_TITLE)}</div>
            <div class="ps-hero-subtitle">{html.escape(APP_SUBTITLE)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    processed_df: pd.DataFrame | None = st.session_state["processed_df"]
    app_metadata: Dict[str, Any] | None = st.session_state["app_metadata"]
    model_artifacts: Dict[str, Any] | None = st.session_state["model_artifacts"]

    # --- WELCOME / EMPTY STATE WHEN NO DATASET IS LOADED ---
    if processed_df is None or app_metadata is None or model_artifacts is None:
        st.info(
            "Paste a Google Play Store URL or Package ID in the left sidebar, choose Simple or "
            "Advanced Mode, and click **Analyze Reviews** to launch the sentiment pipeline."
        )
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                <div class="ps-guide-card">
                    <h4>1. Dynamic Ingestion</h4>
                    <p>Extracts live Indonesian user reviews and application metadata directly from any public Google Play Store link with automatic username privacy masking.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="ps-guide-card">
                    <h4>2. Leakage-Free ML Pipeline</h4>
                    <p>Applies automated text preprocessing, stratified 80:20 splitting, TF-IDF vectorization (1–2 n-grams), and Multinomial Naive Bayes classification.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="ps-guide-card">
                    <h4>3. Interactive & Exportable</h4>
                    <p>Filter by date range, star rating, app version, or keywords without re-scraping, test custom text live, and download all charts (.png) and data (.csv).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Sample Google Play Store Links for Quick Testing"):
            st.code(
                "https://play.google.com/store/apps/details?id=com.shopee.id\n"
                "https://play.google.com/store/apps/details?id=com.gojek.app\n"
                "https://play.google.com/store/apps/details?id=com.tokopedia.tkpd\n"
                "https://play.google.com/store/apps/details?id=com.kai.kaiticketing",
                language="text",
            )
        return

    # --- SIDEBAR: IN-MEMORY EXPLORATION FILTERS (PRD MODULE 3) ---
    with st.sidebar:
        st.divider()
        st.markdown("### Exploration Filters")

        include_neutral = st.toggle(
            "Include Neutral (3★) Reviews",
            value=st.session_state["last_include_neutral"],
            help="Toggle 3-star neutral reviews on or off. Retrains the evaluation model on the selected class subset.",
        )

        # Retrain model cleanly if neutral toggle changed (PRD Section 8.2)
        if include_neutral != st.session_state["last_include_neutral"]:
            st.session_state["model_artifacts"] = train_sentiment_model(
                processed_df, include_neutral=include_neutral
            )
            st.session_state["last_include_neutral"] = include_neutral
            model_artifacts = st.session_state["model_artifacts"]

        min_date = processed_df["review_date"].min()
        max_date = processed_df["review_date"].max()
        selected_dates = st.date_input(
            "Review Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        available_stars = [1, 2, 4, 5] if not include_neutral else [1, 2, 3, 4, 5]
        selected_stars = st.multiselect(
            "Star Ratings",
            options=available_stars,
            default=available_stars,
            format_func=lambda s: f"{s}★",
        )

        sentiment_options = (
            ["All Sentiments", "Positive", "Neutral", "Negative"]
            if include_neutral
            else ["All Sentiments", "Positive", "Negative"]
        )
        selected_sentiment = st.selectbox("Sentiment Focus", options=sentiment_options)

        unique_versions = sorted(processed_df["app_version"].unique().tolist())
        selected_versions = st.multiselect(
            "App Version",
            options=unique_versions,
            default=[],
            placeholder="All versions",
        )

        keyword_query = st.text_input(
            "Keyword Search in Reviews",
            placeholder="e.g., error, login, cepat, bagus",
        ).strip().lower()

    # Apply in-memory filters
    filtered_df = processed_df.copy()
    if not include_neutral:
        filtered_df = filtered_df[filtered_df["sentiment_label"] != "Neutral"]

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_d, end_d = selected_dates
        filtered_df = filtered_df[
            (filtered_df["review_date"] >= start_d) & (filtered_df["review_date"] <= end_d)
        ]
    elif not isinstance(selected_dates, tuple):
        filtered_df = filtered_df[filtered_df["review_date"] == selected_dates]

    if selected_stars:
        filtered_df = filtered_df[filtered_df["rating"].isin(selected_stars)]
    else:
        filtered_df = filtered_df.iloc[0:0]

    if selected_sentiment != "All Sentiments":
        filtered_df = filtered_df[filtered_df["sentiment_label"] == selected_sentiment]

    if selected_versions:
        filtered_df = filtered_df[filtered_df["app_version"].isin(selected_versions)]

    if keyword_query:
        filtered_df = filtered_df[
            filtered_df["original_review"].str.lower().str.contains(keyword_query, regex=False)
            | filtered_df["clean_review"].str.lower().str.contains(keyword_query, regex=False)
        ]

    # --- RENDER PROFILE CARD & KPI SUMMARY ROW ---
    render_app_profile_card(app_metadata)
    render_kpi_cards(filtered_df, model_artifacts, theme_mode)

    st.caption(
        "Methodology Note: Sentiment classes are derived via weak-supervision proxy labeling from user star ratings "
        "(4★–5★ Positive, 3★ Neutral, 1★–2★ Negative). Exploration filters update dashboard charts instantly without re-scraping."
    )

    if filtered_df.empty:
        st.warning(
            "No reviews match your current sidebar filter combination. "
            "Adjust the date range, star ratings, or keyword filter to restore results."
        )
        return

    # --- FOUR-TAB ANALYTICS WORKSPACE (PRD SECTION 5.2) ---
    tab_overview, tab_keywords, tab_model, tab_data = st.tabs(
        [
            "Overview & Trends",
            "Keywords & WordCloud",
            "Model Evaluation & Simulator",
            "Explore & Export Data",
        ]
    )

# TAB 1: OVERVIEW & TRENDS
    with tab_overview:
        col_left, col_right = st.columns(2)
        with col_left:
            fig_donut = build_sentiment_donut(filtered_df, theme_mode)
            st.plotly_chart(fig_donut, use_container_width=True, theme=None)
            render_png_download_button(
                fig_donut,
                f"{app_metadata['app_id']}_sentiment_donut.png",
                key="dl_donut",
                theme_mode=theme_mode,
            )

        with col_right:
            fig_rating = build_rating_distribution(filtered_df, theme_mode)
            st.plotly_chart(fig_rating, use_container_width=True, theme=None)
            render_png_download_button(
                fig_rating,
                f"{app_metadata['app_id']}_rating_distribution.png",
                key="dl_rating",
                theme_mode=theme_mode,
            )

        st.divider()
        fig_trend = build_sentiment_trend(filtered_df, theme_mode)
        st.plotly_chart(fig_trend, use_container_width=True, theme=None)
        render_png_download_button(
            fig_trend,
            f"{app_metadata['app_id']}_sentiment_trend.png",
            key="dl_trend",
            theme_mode=theme_mode,
        )

    # TAB 2: KEYWORDS & WORDCLOUD
    with tab_keywords:
        fig_neg_kw, fig_pos_kw = build_top_keywords_charts(filtered_df, theme_mode, top_n=10)
        kw_col1, kw_col2 = st.columns(2)

        with kw_col1:
            if fig_neg_kw is not None:
                st.plotly_chart(fig_neg_kw, use_container_width=True, theme=None)
                render_png_download_button(
                    fig_neg_kw,
                    f"{app_metadata['app_id']}_top_negative_keywords.png",
                    key="dl_neg_kw",
                    theme_mode=theme_mode,
                )
            else:
                st.info("Not enough Negative reviews in the current filter to compute top TF-IDF terms.")

        with kw_col2:
            if fig_pos_kw is not None:
                st.plotly_chart(fig_pos_kw, use_container_width=True, theme=None)
                render_png_download_button(
                    fig_pos_kw,
                    f"{app_metadata['app_id']}_top_positive_keywords.png",
                    key="dl_pos_kw",
                    theme_mode=theme_mode,
                )
            else:
                st.info("Not enough Positive reviews in the current filter to compute top TF-IDF terms.")

        st.divider()
        st.markdown("#### Dual Sentiment WordClouds")
        wc_col1, wc_col2 = st.columns(2)

        with wc_col1:
            st.markdown("**Negative Sentiment WordCloud**")
            neg_wc_bytes = generate_wordcloud_image(filtered_df, "Negative", theme_mode)
            if neg_wc_bytes is not None:
                st.image(neg_wc_bytes, use_container_width=True)
                st.download_button(
                    label="Download Negative WordCloud (.png)",
                    data=neg_wc_bytes,
                    file_name=f"{app_metadata['app_id']}_negative_wordcloud.png",
                    mime="image/png",
                    key="dl_neg_wc",
                    use_container_width=True,
                )
            else:
                st.info("Insufficient Negative review vocabulary to generate a WordCloud.")

        with wc_col2:
            st.markdown("**Positive Sentiment WordCloud**")
            pos_wc_bytes = generate_wordcloud_image(filtered_df, "Positive", theme_mode)
            if pos_wc_bytes is not None:
                st.image(pos_wc_bytes, use_container_width=True)
                st.download_button(
                    label="Download Positive WordCloud (.png)",
                    data=pos_wc_bytes,
                    file_name=f"{app_metadata['app_id']}_positive_wordcloud.png",
                    mime="image/png",
                    key="dl_pos_wc",
                    use_container_width=True,
                )
            else:
                st.info("Insufficient Positive review vocabulary to generate a WordCloud.")

    # TAB 3: MODEL EVALUATION & LIVE SIMULATOR
    with tab_model:
        if model_artifacts.get("warning_message"):
            st.info(model_artifacts["warning_message"])

        if not model_artifacts.get("is_trained"):
            st.warning(model_artifacts.get("status_message", "Model could not be trained."))
        else:
            st.markdown("#### Multinomial Naive Bayes Evaluation (80:20 Train-Test Split)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{model_artifacts['accuracy'] * 100:.2f}%")
            m2.metric("Macro Precision", f"{model_artifacts['precision_macro'] * 100:.2f}%")
            m3.metric("Macro Recall", f"{model_artifacts['recall_macro'] * 100:.2f}%")
            m4.metric("Macro F1-Score", f"{model_artifacts['f1_macro'] * 100:.2f}%")

            eval_left, eval_right = st.columns([1.1, 1])
            with eval_left:
                fig_cm = build_confusion_matrix_figure(
                    model_artifacts["confusion_matrix"],
                    model_artifacts["class_labels"],
                    theme_mode,
                )
                st.plotly_chart(fig_cm, use_container_width=True)
                render_png_download_button(
                    fig_cm,
                    f"{app_metadata['app_id']}_confusion_matrix.png",
                    key="dl_cm",
                )

            with eval_right:
                st.markdown("**Classification Report (Test Fold)**")
                st.dataframe(
                    model_artifacts["classification_report_df"],
                    use_container_width=True,
                )
                st.caption(
                    f"Training samples: {model_artifacts['train_size']} | "
                    f"Testing samples: {model_artifacts['test_size']} | "
                    f"Vectorizer: TF-IDF (1–2 n-grams, max 3,000 features)"
                )

            st.divider()
            st.markdown("#### Live Sentiment Prediction Simulator")
            st.write(
                "Type any custom Indonesian app review sentence below to test the trained model in real time:"
            )

            sample_input = st.text_area(
                "Custom Review Text",
                placeholder="Contoh: Aplikasinya sering force close setelah update terbaru, tolong segera diperbaiki.",
                height=100,
            )

            if st.button("Predict Sentiment", type="primary", key="btn_predict_live"):
                if not sample_input.strip():
                    st.warning("Please enter a review sentence to run prediction.")
                else:
                    pred_result = predict_single_text(model_artifacts["pipeline"], sample_input)
                    if not pred_result["is_valid"]:
                        st.warning(pred_result["message"])
                    else:
                        label = pred_result["predicted_label"]
                        if label == "Positive":
                            st.success(f"Predicted Sentiment: **{label}**")
                        elif label == "Negative":
                            st.error(f"Predicted Sentiment: **{label}**")
                        else:
                            st.warning(f"Predicted Sentiment: **{label}**")

                        st.caption(f"Preprocessed Tokens: `{pred_result['cleaned_text']}`")

                        probs = pred_result.get("probabilities", {})
                        if probs:
                            st.markdown("**Class Confidence Distribution:**")
                            for cls_name, prob_pct in sorted(
                                probs.items(), key=lambda item: item[1], reverse=True
                            ):
                                st.write(f"{cls_name}: **{prob_pct:.2f}%**")
                                st.progress(min(max(int(round(prob_pct)), 0), 100))

    # TAB 4: EXPLORE & EXPORT DATA
    with tab_data:
        exp_col1, exp_col2 = st.columns([2, 1])
        with exp_col1:
            st.markdown(
                f"Showing **{len(filtered_df):,}** of **{len(processed_df):,}** total scraped reviews "
                "(Usernames are automatically masked to protect reviewer privacy)."
            )
        with exp_col2:
            csv_bytes = dataframe_to_csv_bytes(filtered_df)
            st.download_button(
                label="Download Dataset (.csv)",
                data=csv_bytes,
                file_name=f"{app_metadata['app_id']}_sentiment_reviews.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        display_cols = [
            "masked_user",
            "review_date",
            "app_version",
            "rating",
            "sentiment_label",
            "original_review",
            "clean_review",
        ]
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            height=460,
            column_config={
                "masked_user": "Reviewer (Masked)",
                "review_date": "Date (WIB)",
                "app_version": "Version",
                "rating": st.column_config.NumberColumn("Stars", format="%d ★"),
                "sentiment_label": "Sentiment",
                "original_review": "Original Review",
                "clean_review": "Preprocessed Text",
            },
        )


if __name__ == "__main__":
    main()