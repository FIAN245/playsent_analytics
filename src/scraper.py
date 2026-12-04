"""Google Play Store URL parser, metadata fetcher, review scraper, and PII masker."""

import re
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

import pandas as pd
import streamlit as st
from google_play_scraper import Sort, app, reviews

PACKAGE_ID_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*(\.[a-zA-Z0-9_]+)+$")


def extract_package_id(raw_input: str) -> Tuple[bool, str, str]:
    """Validate and extract the Android package ID from a Play Store URL or raw ID.

    Args:
        raw_input: Full Google Play Store URL or direct package identifier.

    Returns:
        Tuple of (is_valid, package_id, error_message).
    """
    cleaned_input = (raw_input or "").strip()
    if not cleaned_input:
        return (
            False,
            "",
            "Please enter a Google Play Store URL or an Android Package ID.",
        )

    # Case 1: Input looks like a URL
    if cleaned_input.startswith(("http://", "https://")) or "play.google.com" in cleaned_input:
        normalized_url = (
            cleaned_input
            if cleaned_input.startswith(("http://", "https://"))
            else f"https://{cleaned_input}"
        )
        parsed = urlparse(normalized_url)
        domain = parsed.netloc.lower()

        if "play.google.com" not in domain:
            return (
                False,
                "",
                "Unsupported domain. Please use a valid Google Play Store link "
                "(e.g., https://play.google.com/store/apps/details?id=com.shopee.id).",
            )

        query_params = parse_qs(parsed.query)
        package_id = query_params.get("id", [""])[0].strip()

        if not package_id or not PACKAGE_ID_PATTERN.match(package_id):
            return (
                False,
                "",
                "Could not find a valid 'id' parameter in the Play Store URL. "
                "Example: https://play.google.com/store/apps/details?id=com.gojek.app",
            )

        return True, package_id, ""

    # Case 2: Input is a direct package ID (e.g., com.tokopedia.tkpd)
    if PACKAGE_ID_PATTERN.match(cleaned_input):
        return True, cleaned_input, ""

    return (
        False,
        "",
        "Invalid format. Enter a Play Store URL (https://play.google.com/store/apps/details?id=...) "
        "or a valid Package ID (e.g., com.shopee.id).",
    )


def mask_username(username: Any) -> str:
    """Mask reviewer names to protect user privacy (PRD F-24).

    Example:
        'Rizky Pratama' -> 'R***y P*****a'
    """
    if not isinstance(username, str) or not username.strip():
        return "A*******s"

    masked_tokens = []
    for token in username.strip().split():
        if len(token) == 1:
            masked_tokens.append("*")
        elif len(token) == 2:
            masked_tokens.append(f"{token[0]}*")
        else:
            masked_tokens.append(f"{token[0]}{'*' * (len(token) - 2)}{token[-1]}")

    return " ".join(masked_tokens)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_app_metadata(package_id: str) -> Tuple[bool, Dict[str, Any], str]:
    """Fetch public application profile metadata from Google Play Store."""
    try:
        details = app(package_id, lang="id", country="id")
        metadata = {
            "app_id": details.get("appId", package_id),
            "title": details.get("title", package_id),
            "developer": details.get("developer", "Unknown Developer"),
            "genre": details.get("genre", "Uncategorized"),
            "score": round(float(details["score"]), 2) if details.get("score") is not None else None,
            "ratings": details.get("ratings"),
            "reviews_count": details.get("reviews"),
            "installs": details.get("installs", "N/A"),
            "icon": details.get("icon", ""),
            "url": details.get("url", f"https://play.google.com/store/apps/details?id={package_id}"),
        }
        return True, metadata, ""
    except Exception as exc:
        return (
            False,
            {},
            f"Unable to retrieve metadata for '{package_id}'. Ensure the app exists and is public. "
            f"(Detail: {exc})",
        )


@st.cache_data(ttl=3600, show_spinner=False)
def scrape_playstore_reviews(package_id: str, count: int) -> pd.DataFrame:
    """Scrape newest Indonesian reviews from Google Play Store and mask user identities.

    Args:
        package_id: Verified Android package identifier.
        count: Maximum number of reviews to retrieve (1 to 1000).

    Returns:
        DataFrame with standardized columns and masked usernames.
    """
    raw_reviews, _ = reviews(
        package_id,
        lang="id",
        country="id",
        sort=Sort.NEWEST,
        count=count,
    )

    if not raw_reviews:
        return pd.DataFrame()

    df = pd.DataFrame(raw_reviews)

    # Build standardized DataFrame with immediate privacy masking
    standardized = pd.DataFrame()
    standardized["masked_user"] = df.get("userName", pd.Series(dtype=str)).apply(mask_username)

    # Normalize timestamps consistently to Asia/Jakarta (WIB)
    timestamps = pd.to_datetime(df.get("at"), errors="coerce")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("UTC").dt.tz_convert("Asia/Jakarta")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Jakarta")

    standardized["review_datetime"] = timestamps
    standardized["review_date"] = timestamps.dt.date
    standardized["app_version"] = (
        df.get("reviewCreatedVersion", pd.Series(dtype=str))
        .fillna("Unknown")
        .replace("", "Unknown")
    )
    standardized["rating"] = pd.to_numeric(df.get("score"), errors="coerce").fillna(0).astype(int)
    standardized["original_review"] = df.get("content", pd.Series(dtype=str)).fillna("").astype(str)

    # Drop invalid rating rows if any
    standardized = standardized[standardized["rating"].between(1, 5)].reset_index(drop=True)
    return standardized