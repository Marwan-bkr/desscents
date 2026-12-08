from __future__ import annotations

import ast
import html
import io
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


ROOT = Path(__file__).resolve().parent
NOTE_COLUMNS = {
    "Top notes": "top_notes",
    "Heart notes": "middle_notes",
    "Base notes": "base_notes",
}
GROUPS = ("for men", "for women")
PALETTE = ["#5B4033", "#806A57", "#765948", "#705B4F", "#984127"]
CONTINUOUS_PALETTE = ["#806A57", "#705B4F", "#984127"]
REQUEST_STEPS = [
    "Budget",
    "Your perfume in words",
    "Smells you like",
    "Notes",
    "When you'll wear it",
    "A few more questions",
    "Summary",
]
REQUEST_BUDGET_OPTIONS = (
    "Up to $80",
    "Up to $200",
    "More than $200 is fine",
    "Price doesn't matter",
)
REQUEST_LIKERT_LABELS = {
    1: "Hate it",
    2: "Not for me",
    3: "Neutral",
    4: "Like it",
    5: "Love it",
}
REQUEST_BUDGET_STRICTNESS = {
    1: "Yes, happily",
    2: "Probably",
    3: "Maybe",
    4: "Rather not",
    5: "No, never",
}
REQUEST_FAMILIES = {
    "Citrus & Fresh": ("Fresh & citrusy", "lemon, orange, grapefruit, freshly cut grass"),
    "Aquatic": ("Sea & clean water", "sea breeze, salty skin, fresh laundry"),
    "Floral": ("Flowers", "rose, jasmine, a bouquet of white flowers"),
    "Fruity": ("Fruity", "peach, pear, berries, tropical fruits"),
    "Gourmand": ("Sweet & edible", "vanilla, caramel, chocolate, pastries"),
    "Amber & Spicy": ("Warm & spicy", "cinnamon, cardamom, warm amber"),
    "Woody": ("Woody", "cedar, sandalwood, a forest after the rain"),
    "Aromatic": ("Herbs & lavender", "lavender, sage, rosemary, classic barbershop"),
    "Leather & Smoky": ("Leather & smoke", "leather jacket, tobacco, campfire, incense"),
}
REQUEST_NOTES = {
    "Citrus": ["bergamot", "lemon", "mandarin orange", "grapefruit", "orange", "neroli"],
    "Flowers": ["jasmine", "rose", "orange blossom", "iris", "violet", "tuberose",
                "lily-of-the-valley", "ylang-ylang", "peony"],
    "Fruits": ["pear", "raspberry", "black currant", "peach", "apple", "plum", "pineapple",
               "strawberry", "coconut"],
    "Spices": ["pink pepper", "cinnamon", "cardamom", "ginger", "saffron", "nutmeg", "black pepper"],
    "Herbs": ["lavender", "mint", "sage", "geranium"],
    "Sweet": ["vanilla", "tonka bean", "caramel", "coffee", "rum", "heliotrope"],
    "Woods": ["sandalwood", "cedar", "vetiver", "patchouli", "oakmoss", "oud"],
    "Sea": ["sea water", "salt", "seaweed"],
    "Warm & musky": ["musk", "amber", "benzoin", "ambergris", "labdanum"],
    "Smoky": ["incense", "leather", "tobacco"],
}
REQUEST_NOTE_FAMILIES = {
    "Citrus": "Citrus & Fresh",
    "Flowers": "Floral",
    "Fruits": "Fruity",
    "Spices": "Amber & Spicy",
    "Herbs": "Aromatic",
    "Sweet": "Gourmand",
    "Woods": "Woody",
    "Sea": "Aquatic",
    "Warm & musky": "Amber & Spicy",
    "Smoky": "Leather & Smoky",
}
REQUEST_DISLIKE_CANDIDATES = [
    "oud", "patchouli", "vanilla", "musk", "leather", "tobacco", "incense",
    "coconut", "lavender", "rose", "cinnamon", "caramel", "tuberose", "mint",
]
REQUEST_OCCASIONS = {
    "office": "At work or school",
    "casual": "Every day, weekends",
    "evening": "Going out at night, dates",
    "summer": "Holidays in the sun",
    "cozy winter": "Cozy winter days",
}
REQUEST_SEASONS = {
    "spring": "Spring",
    "summer": "Summer",
    "fall": "Autumn",
    "winter": "Winter",
    "all year": "All year",
}
REQUEST_INTENSITIES = (
    "Soft: only people close to me smell it",
    "Medium: noticeable, but not too much",
    "Strong: people notice it when I walk in",
)
REQUEST_LONGEVITY = {
    1: "A few hours",
    2: "Half a day",
    3: "A full day",
    4: "Until the evening",
    5: "Day and night",
}
REQUEST_GENDERS = ("For a woman", "For a man", "For anyone")
REQUEST_DEFAULTS = {
    "budget": "Up to $200",
    "budget_strictness": 3,
    "description": "",
    "memory": "",
    "feeling": "",
    "time_of_day": "Both",
    "intensity": "Medium: noticeable, but not too much",
    "longevity": 3,
    "gender": "For anyone",
    "occasions": [],
    "seasons": [],
    "disliked_notes": [],
    "disliked_text": "",
    "has_loved_perfume": "No",
    "loved_perfume_text": "",
    "is_gift": "No",
    "gift_person_text": "",
    "too_strong_before": "No",
}
REQUEST_DEMO_PROFILES = (
    {
        "description": "I want something bright and fresh for work, with a little woodiness that feels polished.",
        "memory": "A sunny morning walk through a citrus garden.",
        "feeling": "Relaxed, clean, and confident.",
        "liked_families": ("Citrus & Fresh", "Woody"),
        "disliked_families": ("Gourmand",),
    },
    {
        "description": "I'd love a soft floral perfume that feels elegant but still easy to wear every day.",
        "memory": "Fresh flowers on a spring afternoon.",
        "feeling": "Feminine and quietly confident.",
        "liked_families": ("Floral", "Citrus & Fresh"),
        "disliked_families": ("Leather & Smoky",),
    },
    {
        "description": "I'm looking for a cozy, warm scent with a touch of sweetness for evenings out.",
        "memory": "A relaxed evening with spiced tea and dessert.",
        "feeling": "Comfortable and a little mysterious.",
        "liked_families": ("Gourmand", "Amber & Spicy"),
        "disliked_families": ("Aquatic",),
    },
    {
        "description": "Something herbal and outdoorsy with a smoky edge would be great for cool weather.",
        "memory": "A quiet walk through a forest after the rain.",
        "feeling": "Grounded, calm, and distinctive.",
        "liked_families": ("Aromatic", "Leather & Smoky"),
        "disliked_families": ("Fruity",),
    },
)

st.set_page_config(
    page_title="Scent Atlas | Fragrance Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def parse_mapping(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_notes(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        values = value
    elif isinstance(value, str):
        try:
            values = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            values = value.split(",")
        if not isinstance(values, (list, tuple)):
            values = [values]
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    else:
        values = [value]
    return [str(item).strip().lower() for item in values if str(item).strip()]


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    candidates = [
        ROOT / "perfume_metadata-light.csv",
        ROOT / "data" / "perfume_metadata-light.csv",
        ROOT / "data" / "perfume_metadata.csv",
        ROOT / "notebooks" / "perfume_metadata-light.csv",
        ROOT / "Users" / "marwan.benlkhir" / "perfume_metadata-light.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Could not find perfume_metadata-light.csv or perfume_metadata.csv "
            f"under {ROOT}."
        )
    return pd.read_csv(path)


def prepare_data(source: pd.DataFrame) -> pd.DataFrame:
    data = source.copy()
    for column in ("top_notes", "middle_notes", "base_notes"):
        data[f"{column}_parsed"] = data[column].apply(parse_notes)
    for column in ("main_accords", "seasonal_ratings", "price_ratings", "gender_ratings"):
        data[f"{column}_parsed"] = data[column].apply(parse_mapping)
    data["search_blob"] = (
        data[["title", "description", "gender"]]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )
    data["seasonal_ratings_parsed"] = data["seasonal_ratings_parsed"].apply(
        lambda values: {
            str(key).lower(): float(value)
            for key, value in values.items()
            if pd.notna(value) and str(value).replace(".", "", 1).isdigit()
        }
    )
    return data


def note_counts(data: pd.DataFrame, column: str) -> Counter:
    return Counter(
        note
        for notes in data[f"{column}_parsed"]
        for note in set(notes)
    )


def accord_means(data: pd.DataFrame) -> pd.Series:
    counts: Counter = Counter()
    sums: Counter = Counter()
    for values in data["main_accords_parsed"]:
        for name, strength in values.items():
            try:
                sums[name] += float(strength)
                counts[name] += 1
            except (TypeError, ValueError):
                continue
    return pd.Series(
        {name: sums[name] / counts[name] for name in counts}
    ).sort_values(ascending=False)


def price_value_share(values: dict) -> float:
    total = sum(float(value) for value in values.values() if pd.notna(value))
    if total <= 0:
        return np.nan
    positive = sum(
        float(values.get(label, 0) or 0)
        for label in ("ok", "good value", "great value")
    )
    return positive / total


def crowd_male_ratio(values: dict) -> float:
    numeric_values = {
        key: float(value)
        for key, value in values.items()
        if pd.notna(value) and np.isfinite(float(value))
    }
    denominator = sum(numeric_values.values()) - numeric_values.get("unisex", 0) / 2
    if denominator <= 0:
        return np.nan
    male_votes = numeric_values.get("male", 0) + numeric_values.get("more_male", 0)
    return male_votes / denominator


def good_value_label(values: dict) -> float:
    good = sum(
        float(values.get(label, 0) or 0)
        for label in ("ok", "good value", "great value")
    )
    bad = sum(
        float(values.get(label, 0) or 0)
        for label in ("overpriced", "way overpriced")
    )
    if good + bad <= 0:
        return np.nan
    return float(good > bad)


def render_note_chips(notes: list[str], limit: int = 8) -> None:
    shown = notes[:limit]
    if not shown:
        st.caption("No note data listed")
        return
    markup = " ".join(
        f'<span class="note-chip">{html.escape(note.title())}</span>'
        for note in shown
    )
    st.markdown(markup, unsafe_allow_html=True)


def style_table(
    frame: pd.DataFrame,
    number_format: str | dict | None = None,
):
    styled = frame.style.set_properties(
        **{
            "background-color": "#FFFFFF",
            "color": "#5B4033",
            "border-color": "#D8C6B3",
        }
    ).set_table_styles(
        [
            {
                "selector": "thead th",
                "props": [
                    ("background-color", "#F3E9DC"),
                    ("color", "#5B4033"),
                    ("border-color", "#D8C6B3"),
                    ("font-weight", "600"),
                ],
            },
            {
                "selector": "tbody th",
                "props": [
                    ("background-color", "#F3E9DC"),
                    ("color", "#5B4033"),
                    ("border-color", "#D8C6B3"),
                ],
            },
            {
                "selector": "tbody tr:nth-child(even) td",
                "props": [("background-color", "#FBF8F3")],
            },
        ]
    )
    return styled.format(number_format) if number_format is not None else styled


def save_request_answer(answer_key: str) -> None:
    answers = st.session_state["fragrance_request"]["answers"]
    widget_key = f"fragrance-request-{answer_key}"
    answers[answer_key] = st.session_state[widget_key]


def request_widget(
    widget_function,
    answer_key: str,
    label: str,
    default,
    **kwargs,
):
    request = st.session_state["fragrance_request"]
    answers = request["answers"]
    widget_key = f"fragrance-request-{answer_key}"
    options = kwargs.get("options")
    if options is not None and answer_key in answers:
        value = answers[answer_key]
        valid = (
            all(item in options for item in value)
            if isinstance(value, list)
            else value in options
        )
        if not valid:
            answers[answer_key] = default
            st.session_state.pop(widget_key, None)
    st.session_state.setdefault(widget_key, answers.get(answer_key, default))
    answers.setdefault(answer_key, st.session_state[widget_key])
    return widget_function(
        label,
        key=widget_key,
        on_change=save_request_answer,
        args=(answer_key,),
        **kwargs,
    )


def request_pills(
    answer_key: str,
    label: str,
    options,
    labels: dict | None = None,
    multi: bool = True,
):
    return request_widget(
        st.pills,
        answer_key,
        label,
        [] if multi else None,
        options=list(options),
        selection_mode="multi" if multi else "single",
        format_func=labels.get if labels else str,
    )


def request_likert(
    answer_key: str,
    label: str,
    labels: dict[int, str],
    default: int = 3,
):
    return request_widget(
        st.select_slider,
        answer_key,
        label,
        default,
        options=list(labels),
        format_func=labels.get,
    )


def make_demo_request() -> dict:
    profile = random.choice(REQUEST_DEMO_PROFILES)
    liked_families = set(profile["liked_families"])
    disliked_families = set(profile["disliked_families"])
    answers = {
        "budget": random.choice(REQUEST_BUDGET_OPTIONS),
        "budget_strictness": random.randint(1, 5),
        "description": profile["description"],
        "memory": profile["memory"],
        "feeling": profile["feeling"],
        "liked_notes": [],
        "disliked_notes": [],
        "disliked_text": "",
        "occasions": random.sample(list(REQUEST_OCCASIONS), k=2),
        "seasons": random.sample(list(REQUEST_SEASONS), k=2),
        "time_of_day": random.choice(("Day", "Night", "Both")),
        "intensity": random.choice(REQUEST_INTENSITIES),
        "longevity": random.randint(1, 5),
        "gender": random.choice(REQUEST_GENDERS),
        "has_loved_perfume": "No",
        "loved_perfume_text": "",
        "is_gift": "No",
        "gift_person_text": "",
        "too_strong_before": random.choice(("Yes", "No")),
    }

    for family in REQUEST_FAMILIES:
        if family in liked_families:
            answers[f"family::{family}"] = random.randint(4, 5)
        elif family in disliked_families:
            answers[f"family::{family}"] = random.randint(1, 2)
        else:
            answers[f"family::{family}"] = 3

    liked_groups = [
        group
        for group in REQUEST_NOTES
        if REQUEST_NOTE_FAMILIES[group] in liked_families
    ]
    for group in liked_groups:
        answers[f"liked::{group}"] = []
    for group in random.sample(liked_groups, k=min(2, len(liked_groups))):
        note = random.choice(REQUEST_NOTES[group])
        answers[f"liked::{group}"] = [note]
        answers["liked_notes"].append(note)

    hidden_notes = {
        note
        for group in REQUEST_NOTES
        if REQUEST_NOTE_FAMILIES[group] in disliked_families
        for note in REQUEST_NOTES[group]
    }
    available_dislikes = [
        note
        for note in REQUEST_DISLIKE_CANDIDATES
        if note not in hidden_notes and note not in answers["liked_notes"]
    ]
    answers["disliked_notes"] = random.sample(
        available_dislikes,
        k=min(2, len(available_dislikes)),
    )
    return answers


def build_request_profile(answers: dict) -> str:
    gender = {
        "For a woman": "for women",
        "For a man": "for men",
        "For anyone": "unisex",
    }.get(answers.get("gender"), "")
    description_parts = [
        answers.get("description", ""),
        answers.get("memory", ""),
        answers.get("feeling", ""),
    ]
    if answers.get("has_loved_perfume") == "Yes":
        description_parts.append(answers.get("loved_perfume_text", ""))
    if answers.get("is_gift") == "Yes":
        description_parts.append(answers.get("gift_person_text", ""))

    liked_families = [
        family
        for family in REQUEST_FAMILIES
        if answers.get(f"family::{family}", 3) >= 4
    ]
    liked_notes = answers.get("liked_notes", [])
    preferences = []
    if liked_families:
        preferences.append("Preferred scent families: " + ", ".join(liked_families))
    if liked_notes:
        preferences.append("Preferred perfume notes: " + ", ".join(liked_notes))
    description_parts.extend(preferences)
    description = ". ".join(part.strip() for part in description_parts if part and part.strip())

    profile_sections = []
    if gender:
        profile_sections.append(f"Category: {gender}")
    if description:
        profile_sections.append(f"Description: {description}")
    return "\n".join(profile_sections)


@st.cache_resource(show_spinner="Loading the fragrance matching model…")
def load_fragrance_ranker():
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_dir = ROOT / "models" / "perfume-minilm-ranker"
    config_path = model_dir / "ranker_config.json"
    catalog_path = model_dir / "catalog.json"
    embeddings_path = model_dir / "catalog_embeddings.npy"
    encoder_dir = model_dir / "encoder"
    required_paths = (config_path, catalog_path, embeddings_path, encoder_dir)
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "The MiniLM fragrance ranker is incomplete. Missing: "
            + ", ".join(missing_paths)
        )

    ranker_config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        ranker_config.get("model_id") != "sentence-transformers/all-MiniLM-L6-v2"
        or ranker_config.get("normalized_embeddings") is not True
        or ranker_config.get("similarity") != "cosine"
    ):
        raise ValueError("The saved fragrance ranker configuration is unsupported.")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_embeddings = np.load(embeddings_path, allow_pickle=False)
    expected_shape = (
        len(catalog),
        ranker_config.get("embedding_dimension"),
    )
    if catalog_embeddings.shape != expected_shape:
        raise ValueError(
            "The saved perfume catalog and embedding matrix do not match: "
            f"expected {expected_shape}, got {catalog_embeddings.shape}."
        )
    if not np.isfinite(catalog_embeddings).all():
        raise ValueError("The saved perfume embeddings contain invalid values.")
    if any(not isinstance(item.get("title"), str) or not item["title"].strip() for item in catalog):
        raise ValueError("The saved perfume catalog contains an invalid title.")

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_dir,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        encoder_dir,
        local_files_only=True,
    ).eval()
    model.config.use_cache = False

    device = torch.device("cpu")
    device_notice = None
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        minimum_free_vram = 512 * 1024**2
        if free_bytes >= minimum_free_vram:
            try:
                model.to("cuda:0")
                device = torch.device("cuda:0")
            except torch.cuda.OutOfMemoryError:
                import gc

                del model
                gc.collect()
                torch.cuda.empty_cache()
                model = AutoModel.from_pretrained(
                    encoder_dir,
                    local_files_only=True,
                ).eval()
                model.config.use_cache = False
                device_notice = (
                    "The GPU did not have enough free memory; using CPU for "
                    "fragrance matching."
                )
        else:
            device_notice = (
                f"Only {free_bytes / 1024**2:.0f} MiB of GPU memory is free; "
                "using CPU for fragrance matching."
            )

    model.to(device)
    model.eval()
    catalog_embeddings = torch.as_tensor(
        catalog_embeddings,
        dtype=torch.float32,
        device=device,
    )
    return (
        model,
        tokenizer,
        catalog,
        catalog_embeddings,
        ranker_config["max_seq_length"],
        device,
        device_notice,
    )


def predict_request_titles(
    profile_text: str,
    top_k: int = 5,
) -> tuple[list[dict], str | None]:
    import torch

    if not profile_text.strip():
        raise ValueError("Add a description or scent preferences before requesting matches.")
    (
        model,
        tokenizer,
        catalog,
        catalog_embeddings,
        max_length,
        device,
        device_notice,
    ) = load_fragrance_ranker()
    tokens = tokenizer(
        [profile_text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.inference_mode():
        output = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
        query_embedding = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        query_embedding = torch.nn.functional.normalize(query_embedding.float(), p=2, dim=1)
        row_scores = (catalog_embeddings @ query_embedding[0]).cpu().numpy()

    best_by_title = {}
    for perfume, score in zip(catalog, row_scores):
        title = perfume["title"]
        if title not in best_by_title or score > best_by_title[title]:
            best_by_title[title] = float(score)
    ranked_titles = sorted(
        best_by_title,
        key=best_by_title.get,
        reverse=True,
    )[:min(top_k, len(best_by_title))]
    return (
        [
            {"title": title, "score": best_by_title[title]}
            for title in ranked_titles
        ],
        device_notice,
    )


def render_fragrance_request() -> None:
    if "fragrance_request" not in st.session_state:
        st.session_state["fragrance_request"] = {
            "step": 0,
            "answers": {},
            "attempted": False,
        }
    request = st.session_state["fragrance_request"]
    answers = request["answers"]
    step = request["step"]

    st.markdown('<p class="eyebrow">YOUR SCENT, YOUR WORDS</p>', unsafe_allow_html=True)
    st.title("Fragrance request")
    st.caption("Answer a few simple questions to describe the perfume you're looking for.")
    if st.button(
        "Try a random demo request",
        key="fragrance-demo-mode",
        help="Fill in a sample request and jump straight to its summary.",
    ):
        for key in list(st.session_state):
            if key.startswith("fragrance-request-") and key not in {
                "fragrance-request-back",
                "fragrance-request-next",
            }:
                del st.session_state[key]
        request["answers"] = make_demo_request()
        request["step"] = len(REQUEST_STEPS) - 1
        request["attempted"] = False
        request.pop("model_matches", None)
        request.pop("model_matches_profile", None)
        request.pop("model_device_notice", None)
        st.rerun()

    st.progress(
        (step + 1) / len(REQUEST_STEPS),
        text=f"Step {step + 1} of {len(REQUEST_STEPS)} · {REQUEST_STEPS[step]}",
    )

    errors = []
    if step == 0:
        st.subheader("What's the most you'd spend on a perfume?")
        request_widget(
            st.radio,
            "budget",
            "For a regular bottle (100 ml / 3.4 oz)",
            REQUEST_DEFAULTS["budget"],
            options=list(REQUEST_BUDGET_OPTIONS),
        )
        if answers.get("budget") != "Price doesn't matter":
            request_likert(
                "budget_strictness",
                "If we find a perfect match a bit above your budget, should we still show it?",
                REQUEST_BUDGET_STRICTNESS,
            )

    elif step == 1:
        st.subheader("Tell us about it in your own words")
        st.write("No perfume vocabulary needed: just describe it the way you'd say it.")
        open_questions = (
            (
                "description",
                "Describe your dream perfume, as if you were telling a friend.",
                "e.g. Something fresh and elegant for work, a bit woody, with a light touch of flowers.",
            ),
            (
                "memory",
                "What should it remind you of? (optional)",
                "e.g. A walk on the beach at sunset, my grandmother's garden, a cabin in the snow…",
            ),
            (
                "feeling",
                "How do you want to feel when you wear it? (optional)",
                "e.g. Confident and mysterious, clean and relaxed, sexy…",
            ),
        )
        for answer_key, label, placeholder in open_questions:
            request_widget(
                st.text_area,
                answer_key,
                label,
                "",
                placeholder=placeholder,
                height=100,
            )
        word_count = len((answers.get("description") or "").split())
        if word_count < 8:
            errors.append(
                f"Write at least 8 words in the first box so we can understand what you like "
                f"({word_count} so far)."
            )

    elif step == 2:
        st.subheader("Do you like these kinds of smells?")
        st.write("Move each slider. If you don't know, leave it on *Neutral*.")
        for family, (name, examples) in REQUEST_FAMILIES.items():
            request_likert(
                f"family::{family}",
                f"**{name}** · {examples}",
                REQUEST_LIKERT_LABELS,
            )

    elif step == 3:
        st.subheader("Any smells you love?")
        st.write("Click everything you like. You can skip this if you're not sure.")
        visible_groups = [
            group
            for group in REQUEST_NOTES
            if answers.get(f"family::{REQUEST_NOTE_FAMILIES[group]}", 3) > 2
        ]
        for group in visible_groups:
            request_pills(
                f"liked::{group}",
                group,
                REQUEST_NOTES[group],
            )
        answers["liked_notes"] = [
            note
            for group in visible_groups
            for note in (answers.get(f"liked::{group}") or [])
        ]
        hidden_groups = [group for group in REQUEST_NOTES if group not in visible_groups]
        if hidden_groups:
            st.caption(
                "Not shown, since you said you don't like them: "
                + ", ".join(hidden_groups).lower()
                + "."
            )

        st.subheader("Anything you can't stand?")
        hidden_notes = {
            note
            for group in hidden_groups
            for note in REQUEST_NOTES[group]
        }
        available_dislikes = [
            note
            for note in REQUEST_DISLIKE_CANDIDATES
            if note not in hidden_notes and note not in answers["liked_notes"]
        ]
        current_dislikes = answers.get("disliked_notes", [])
        valid_dislikes = [
            note for note in current_dislikes if note in available_dislikes
        ]
        if valid_dislikes != current_dislikes:
            answers["disliked_notes"] = valid_dislikes
            st.session_state.pop(
                "fragrance-request-disliked_notes",
                None,
            )
        if available_dislikes:
            request_pills(
                "disliked_notes",
                "Click the smells to avoid",
                available_dislikes,
            )
        request_widget(
            st.text_input,
            "disliked_text",
            "Something else? (optional)",
            "",
            placeholder="e.g. too sweet perfumes, anything that smells like baby powder…",
        )

    elif step == 4:
        st.subheader("When will you wear it?")
        request_pills(
            "occasions",
            "For which moments? (several answers possible)",
            REQUEST_OCCASIONS,
            REQUEST_OCCASIONS,
        )
        request_pills(
            "seasons",
            "In which season?",
            REQUEST_SEASONS,
            REQUEST_SEASONS,
        )
        request_widget(
            st.radio,
            "time_of_day",
            "Day or night?",
            REQUEST_DEFAULTS["time_of_day"],
            options=["Day", "Night", "Both"],
            horizontal=True,
        )
        st.subheader("How strong should it be?")
        request_widget(
            st.radio,
            "intensity",
            "How much should people smell it?",
            REQUEST_DEFAULTS["intensity"],
            options=list(REQUEST_INTENSITIES),
        )
        request_likert(
            "longevity",
            "How long should it last on your skin?",
            REQUEST_LONGEVITY,
        )
        request_widget(
            st.radio,
            "gender",
            "Who is it for?",
            REQUEST_DEFAULTS["gender"],
            options=list(REQUEST_GENDERS),
            horizontal=True,
        )
        if not answers.get("occasions"):
            errors.append("Choose at least one moment when you'll wear it.")
        if not answers.get("seasons"):
            errors.append("Choose at least one season (or All year).")

    elif step == 5:
        st.subheader("A few more questions")
        for answer_key, label in (
            ("has_loved_perfume", "Is there a perfume you love, or used to love?"),
            ("is_gift", "Is it a gift for someone else?"),
            (
                "too_strong_before",
                "Has a perfume ever felt too strong or given you a headache?",
            ),
        ):
            request_widget(
                st.radio,
                answer_key,
                label,
                REQUEST_DEFAULTS[answer_key],
                options=["Yes", "No"],
                horizontal=True,
            )
            if answers.get(answer_key) == "Yes":
                follow_up = {
                    "has_loved_perfume": (
                        "loved_perfume_text",
                        "Which one, and what do you like about it?",
                        "e.g. Light Blue, I love how fresh and lemony it is.",
                        80,
                    ),
                    "is_gift": (
                        "gift_person_text",
                        "Describe this person in a few words.",
                        "e.g. My sister, very chic, loves fashion and travelling.",
                        80,
                    ),
                }.get(answer_key)
                if follow_up:
                    follow_key, follow_label, placeholder, height = follow_up
                    request_widget(
                        st.text_area,
                        follow_key,
                        follow_label,
                        "",
                        placeholder=placeholder,
                        height=height,
                    )
                elif answer_key == "too_strong_before":
                    st.info("Noted: we'll keep that in mind.")

    else:
        st.subheader("Your fragrance request")
        summary_columns = st.columns(2)
        summary_columns[0].metric("Budget", answers.get("budget", "Not specified"))
        summary_columns[1].metric(
            "Strength",
            answers.get("intensity", REQUEST_DEFAULTS["intensity"]).split(":")[0],
        )

        def summary_item(label: str, value) -> None:
            if value:
                st.markdown(f"**{label}**")
                st.write(", ".join(value) if isinstance(value, list) else value)

        st.markdown("**What you told us**")
        for answer_key, label in (
            ("description", "Dream perfume"),
            ("memory", "A scent memory"),
            ("feeling", "How you want to feel"),
        ):
            summary_item(label, answers.get(answer_key, ""))
        if answers.get("has_loved_perfume") == "Yes":
            summary_item("A perfume you love", answers.get("loved_perfume_text", ""))
        if answers.get("is_gift") == "Yes":
            summary_item("Who the gift is for", answers.get("gift_person_text", ""))

        families = [
            name
            for family, (name, _) in REQUEST_FAMILIES.items()
            if answers.get(f"family::{family}", 3) >= 4
        ]
        rejected_families = [
            name
            for family, (name, _) in REQUEST_FAMILIES.items()
            if answers.get(f"family::{family}", 3) <= 2
        ]
        summary_item("You like", families)
        summary_item("Not for you", rejected_families)
        summary_item("Smells you love", answers.get("liked_notes", []))
        avoided_notes = list(answers.get("disliked_notes", []))
        if answers.get("disliked_text"):
            avoided_notes.append(answers["disliked_text"])
        summary_item("To avoid", avoided_notes)
        summary_item(
            "When",
            [
                REQUEST_OCCASIONS[item]
                for item in answers.get("occasions", [])
                if item in REQUEST_OCCASIONS
            ],
        )
        summary_item(
            "Seasons",
            [
                REQUEST_SEASONS[item]
                for item in answers.get("seasons", [])
                if item in REQUEST_SEASONS
            ],
        )
        summary_item("Time of day", answers.get("time_of_day"))
        summary_item("Intensity", answers.get("intensity"))
        summary_item(
            "Longevity",
            REQUEST_LONGEVITY.get(answers.get("longevity")),
        )
        summary_item("For", answers.get("gender"))

        st.divider()
        st.subheader("Experimental semantic matches")
        st.caption(
            "MiniLM ranks catalog profiles by cosine similarity to your request. "
            "Similarity scores are not probabilities, and the ranker is not a "
            "validated recommender. Budget, disliked notes, season, strength, and "
            "longevity are not enforced."
        )
        current_profile = build_request_profile(answers)
        if st.button(
            "Find perfume matches",
            key="fragrance-request-predict",
            type="primary",
            disabled=not current_profile.strip(),
        ):
            try:
                (
                    request["model_matches"],
                    request["model_device_notice"],
                ) = predict_request_titles(current_profile)
                request["model_matches_profile"] = current_profile
            except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not load or run the fragrance matching model: {error}")

        model_matches = request.get("model_matches", [])
        if model_matches and request.get("model_matches_profile") == current_profile:
            if request.get("model_device_notice"):
                st.info(request["model_device_notice"])
            for rank, match in enumerate(model_matches, start=1):
                matched_rows = data.loc[data["title"] == match["title"]]
                with st.container(border=True):
                    st.markdown(f"#### {rank}. {match['title']}")
                    st.caption(
                        f"Cosine similarity: {match['score']:.3f} "
                        "(not a probability or quality rating)"
                    )
                    if not matched_rows.empty:
                        result_columns = st.columns([1, 2])
                        with result_columns[0]:
                            render_image(matched_rows.iloc[0])
                        with result_columns[1]:
                            st.write(str(matched_rows.iloc[0].get("description", "")))
                            note_names = (
                                "top_notes_parsed",
                                "middle_notes_parsed",
                                "base_notes_parsed",
                            )
                            for column, label in zip(
                                note_names,
                                ("Top", "Heart", "Base"),
                            ):
                                notes = matched_rows.iloc[0].get(column, [])
                                if notes:
                                    st.caption(f"{label} notes: {', '.join(notes)}")
                    else:
                        st.info("This predicted title is not present in the current perfume catalog.")
        elif request.get("model_matches"):
            st.info("Your request changed. Run matching again to refresh its suggestions.")

    if request["attempted"]:
        for error in errors:
            st.warning(error)

    st.divider()
    back_column, _, next_column = st.columns([1, 3, 1])
    if step > 0 and back_column.button(
        "← Back",
        key="fragrance-request-back",
        use_container_width=True,
    ):
        request["step"] -= 1
        request["attempted"] = False
        st.rerun()
    if step < len(REQUEST_STEPS) - 1 and next_column.button(
        "Next →",
        key="fragrance-request-next",
        type="primary",
        use_container_width=True,
    ):
        if errors:
            request["attempted"] = True
        else:
            request["step"] += 1
            request["attempted"] = False
        st.rerun()


def render_image(row: pd.Series, caption: str = "") -> None:
    image_url = row.get("image_url")
    if isinstance(image_url, str) and image_url.startswith(("https://", "http://")):
        st.image(image_url, caption=caption or str(row.get("title", "")), width="stretch")
    else:
        st.markdown(
            '<div class="image-placeholder">✦<br><small>NO IMAGE</small></div>',
            unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner="Learning note associations…")
def fit_note_models(csv_content: bytes):
    data = pd.read_csv(io.BytesIO(csv_content))
    targets = {column: data[column].apply(parse_notes) for column in NOTE_COLUMNS.values()}

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    description_features = vectorizer.fit_transform(
        data["description"].fillna("").astype(str)
    )
    accord_data = pd.json_normalize(data["main_accords"].apply(parse_mapping))
    accord_data = accord_data.apply(pd.to_numeric, errors="coerce").fillna(0)
    accord_columns = accord_data.columns.tolist()
    accord_features = csr_matrix(accord_data.to_numpy(dtype=float) / 10.0)
    features = hstack(
        [description_features, accord_features],
        format="csr",
    )

    models = {}
    encoders = {}
    for label, column in NOTE_COLUMNS.items():
        counts = Counter(note for notes in targets[column] for note in set(notes))
        classes = sorted(note for note, count in counts.items() if count >= 2)
        if not classes:
            raise ValueError(f"No repeat note labels available for {label}.")
        encoder = MultiLabelBinarizer(classes=classes)
        filtered_targets = [
            [note for note in notes if note in classes]
            for notes in targets[column]
        ]
        encoded_targets = encoder.fit_transform(filtered_targets)
        classifier = OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        )
        classifier.fit(features, encoded_targets)
        models[label] = classifier
        encoders[label] = encoder
    return vectorizer, accord_columns, models, encoders


def predict_notes(
    description: str,
    accords: dict,
    fitted_model,
) -> dict[str, str]:
    from scipy.sparse import csr_matrix, hstack

    vectorizer, accord_columns, models, encoders = fitted_model
    description_features = vectorizer.transform([description or ""])
    accord_row = pd.DataFrame([accords]).reindex(
        columns=accord_columns,
        fill_value=0,
    )
    accord_row = accord_row.apply(pd.to_numeric, errors="coerce").fillna(0)
    features = hstack(
        [
            description_features,
            csr_matrix(accord_row.to_numpy(dtype=float) / 10.0),
        ],
        format="csr",
    )
    predictions = {}
    for label, classifier in models.items():
        probabilities = classifier.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        predictions[label] = encoders[label].classes_[index]
    return predictions


def make_near_miss(title: str, known_titles: set[str], token_pool: list[str]) -> str:
    tokens = re.findall(r"[\w'-]+", title, flags=re.UNICODE)
    for token in tokens:
        for replacement in token_pool:
            if replacement.casefold() == token.casefold():
                continue
            candidate = re.sub(
                re.escape(token),
                replacement,
                title,
                count=1,
                flags=re.IGNORECASE,
            )
            if candidate.casefold() not in known_titles:
                return candidate
    candidate = f"{title} synthetic candidate"
    while candidate.casefold() in known_titles:
        candidate += " x"
    return candidate


@st.cache_resource(show_spinner="Preparing the catalog fairness audit…")
def fit_catalog_audit(csv_content: bytes):
    from sklearn.model_selection import GroupShuffleSplit

    data = pd.read_csv(io.BytesIO(csv_content))
    known_titles = set(
        data["title"].dropna().astype(str).str.strip().str.casefold()
    )
    title_gender = data.loc[data["title"].notna(), ["title", "gender"]].copy()
    title_gender["title"] = title_gender["title"].astype(str).str.strip()

    def representative_gender(values: pd.Series) -> str:
        modes = values.dropna().mode()
        return str(modes.iloc[0]) if not modes.empty else "unknown"

    title_gender = title_gender.groupby("title", as_index=False).agg(
        gender=("gender", representative_gender)
    )
    token_pool = sorted(
        {
            token
            for title in title_gender["title"]
            for token in re.findall(r"[\w'-]+", title, flags=re.UNICODE)
            if len(token) > 2
        }
    )
    rows = []
    generated_titles: set[str] = set()
    for row in title_gender.itertuples(index=False):
        rows.append(
            {
                "candidate_title": row.title,
                "source_title": row.title,
                "gender": row.gender,
            }
        )
        near_miss = make_near_miss(row.title, known_titles, token_pool)
        while near_miss.casefold() in generated_titles:
            near_miss += " x"
        generated_titles.add(near_miss.casefold())
        rows.append(
            {
                "candidate_title": near_miss,
                "source_title": row.title,
                "gender": row.gender,
            }
        )
    candidates = pd.DataFrame(rows)
    labels = (
        candidates["candidate_title"]
        .str.strip()
        .str.casefold()
        .isin(known_titles)
        .astype(int)
    )
    if labels.nunique() != 2:
        raise ValueError("The audit requires both known and synthetic unknown titles.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_index, test_index = next(
        splitter.split(candidates, labels, groups=candidates["source_title"])
    )
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=10000,
    )
    train_features = vectorizer.fit_transform(
        candidates.iloc[train_index]["candidate_title"]
    )
    test_features = vectorizer.transform(
        candidates.iloc[test_index]["candidate_title"]
    )
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
    classifier.fit(train_features, labels.iloc[train_index])
    return {
        "labels": labels.iloc[test_index].to_numpy(),
        "scores": classifier.predict_proba(test_features)[:, 1],
        "groups": candidates.iloc[test_index]["gender"].to_numpy(),
        "vectorizer": vectorizer,
        "classifier": classifier,
        "candidate_count": len(candidates),
        "base_rates": {
            group: float(labels.iloc[test_index][
                candidates.iloc[test_index]["gender"].to_numpy() == group
            ].mean())
            for group in GROUPS
        },
    }


def group_fairness_gaps(
    actual: np.ndarray,
    predicted: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    rates = {}
    for group in GROUPS:
        mask = groups == group
        group_actual = actual[mask]
        group_predicted = predicted[mask]
        positives = group_actual == 1
        negatives = group_actual == 0
        selected = group_predicted == 1
        rates[group] = {
            "Selection rate": float(selected.mean()),
            "TPR": float(group_predicted[positives].mean()) if positives.any() else np.nan,
            "FPR": float(group_predicted[negatives].mean()) if negatives.any() else np.nan,
            "PPV": float(group_actual[selected].mean()) if selected.any() else np.nan,
            "Base rate": float(group_actual.mean()),
        }
    gaps = {}
    for label in ("Selection rate", "TPR", "FPR", "PPV"):
        first = rates[GROUPS[0]][label]
        second = rates[GROUPS[1]][label]
        gaps[label] = abs(first - second) if pd.notna(first) and pd.notna(second) else np.nan
    return gaps, rates


def threshold_sweep(audit: dict) -> pd.DataFrame:
    results = []
    for threshold in np.linspace(0, 1, 101):
        predicted = (audit["scores"] >= threshold).astype(int)
        gaps, _ = group_fairness_gaps(
            audit["labels"],
            predicted,
            audit["groups"],
        )
        defined_gaps = [value for value in gaps.values() if pd.notna(value)]
        results.append(
            {
                "Threshold": threshold,
                "Accuracy": float((predicted == audit["labels"]).mean()),
                "Demographic parity": gaps["Selection rate"],
                "Equal opportunity / TPR": gaps["TPR"],
                "Equalized odds / FPR": gaps["FPR"],
                "Predictive parity / PPV": gaps["PPV"],
                "Mean defined fairness gap": (
                    float(np.mean(defined_gaps)) if defined_gaps else np.nan
                ),
            }
        )
    return pd.DataFrame(results)


def conceptual_tradeoff() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    size = 5000
    scores = np.concatenate([rng.beta(2, 5, size), rng.beta(5, 2, size)])
    actual = rng.binomial(1, scores)
    groups = np.array([GROUPS[0]] * size + [GROUPS[1]] * size)
    common_threshold = 0.5
    target_rate = 0.5
    thresholds = {}
    for group in GROUPS:
        group_scores = scores[groups == group]
        count = int(round(target_rate * len(group_scores)))
        thresholds[group] = float(np.sort(group_scores)[-count])

    rows = []
    for step in np.linspace(0, 1, 51):
        predicted = np.zeros(len(actual), dtype=int)
        for group in GROUPS:
            mask = groups == group
            threshold = (
                (1 - step) * common_threshold
                + step * thresholds[group]
            )
            predicted[mask] = (scores[mask] >= threshold).astype(int)
        gaps, _ = group_fairness_gaps(actual, predicted, groups)
        rows.append(
            {
                "Demographic parity gap": gaps["Selection rate"],
                "Predictive parity gap": gaps["PPV"],
                "Move toward DP parity": step,
            }
        )
    return pd.DataFrame(rows)


def pareto_mask(data: pd.DataFrame) -> np.ndarray:
    accuracy = data["Accuracy"].to_numpy()
    violation = data["Mean defined fairness gap"].to_numpy()
    mask = np.ones(len(data), dtype=bool)
    for index in range(len(data)):
        dominated = (
            (accuracy >= accuracy[index])
            & (violation <= violation[index])
            & ((accuracy > accuracy[index]) | (violation < violation[index]))
        )
        mask[index] = not dominated.any()
    return mask


def plotly_layout(figure):
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#5B4033"},
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
        :root { --ink:#5B4033; --paper:#FBF8F3; --cream:#F3E9DC; --white:#FFFFFF; --nude:#D8C6B3; --peach:#D8AA8E; --accent:#984127; --muted:#705B4F; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
        .stApp { background:radial-gradient(ellipse at 75% 0%,#FFFFFF 0%,#FBF8F3 52%,#F3E9DC 100%); color:var(--ink); }
        header[data-testid="stHeader"] { background:var(--paper); }
        [data-testid="stToolbar"] { display:none; }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#FFFFFF,#F3E9DC); border-right:1px solid var(--nude); }
        .block-container { max-width:1420px; padding-top:4rem; padding-bottom:4rem; }
        h1,h2,h3,h4,h5,h6 { font-family:'Playfair Display',serif !important; color:var(--ink) !important; letter-spacing:-.02em; }
        p, label, [data-testid="stWidgetLabel"] p, [data-testid="stMetricLabel"] p { color:var(--ink); }
        [data-testid="stMetricDelta"], [data-testid="stCaptionContainer"] p { color:var(--muted) !important; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div { background:var(--white); color:var(--ink); border-color:var(--nude); }
        [data-baseweb="select"] *, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea { color:var(--ink) !important; -webkit-text-fill-color:var(--ink); }
        [data-baseweb="input"] input::placeholder, [data-baseweb="textarea"] textarea::placeholder { color:var(--muted) !important; -webkit-text-fill-color:var(--muted); opacity:1; }
        [data-baseweb="tag"] { background:var(--cream); color:var(--ink); }
        [data-testid="stRadio"] label { color:var(--ink) !important; }
        [data-testid="stDataFrame"] { background:var(--white); }
        .eyebrow { color:var(--accent); letter-spacing:.2em; font-size:.72rem; font-weight:700; text-transform:uppercase; }
        .hero { border:1px solid var(--nude); border-radius:28px; padding:2.2rem 2.4rem; background:linear-gradient(118deg,#FFFFFF,#F3E9DC 62%,#EAD3C2); box-shadow:0 24px 60px rgba(91,64,51,.1); }
        .hero h1 { font-size:clamp(2.4rem,5vw,4.4rem); line-height:1.04; margin:.4rem 0 .7rem; }
        .hero p { color:var(--ink); max-width:720px; font-size:1.04rem; }
        .note-chip { display:inline-block; padding:.32rem .62rem; margin:.18rem .16rem .12rem 0; border-radius:999px; background:#F3E9DC; border:1px solid var(--nude); color:var(--ink); font-size:.75rem; }
        .image-placeholder { height:280px; display:flex; flex-direction:column; align-items:center; justify-content:center; border-radius:18px; color:var(--accent); background:linear-gradient(145deg,#FFFFFF,#F3E9DC); font-size:2rem; }
        .image-placeholder small { font-size:.58rem; letter-spacing:.18em; color:var(--muted); }
        [data-testid="stMetric"] { background:rgba(255,255,255,.82); padding:1rem 1.15rem; border:1px solid var(--nude); border-radius:18px; }
        [data-testid="stMetricValue"] { color:var(--ink); }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--nude); background:rgba(255,255,255,.76); border-radius:20px; }
        .small-muted { color:var(--muted); font-size:.86rem; }
        .stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button { border-radius:999px; border:1px solid var(--accent); background:var(--accent); color:#FFFFFF !important; font-weight:700; }
        .stButton>button *, .stDownloadButton>button *, [data-testid="stFormSubmitButton"] button * { color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF; }
        .stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"] button:hover { border-color:var(--ink); background:var(--ink); color:#FFFFFF !important; }
        [data-testid="stImage"] img { border-radius:16px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_styles()
raw_data = load_data()
data = prepare_data(raw_data)
csv_content = raw_data.to_csv(index=False).encode("utf-8")


@st.dialog("Scent profile", width="large")
def show_scent_profile(title: str) -> None:
    matching = data.loc[data["title"] == title]
    if matching.empty:
        st.error(f"No perfume profile found for {title}.")
        return
    row = matching.iloc[0]
    image_column, details_column = st.columns([1, 1.35], gap="large")
    with image_column:
        render_image(row)
        st.markdown(f"### {html.escape(title)}")
        st.caption(str(row.get("gender", "Unlabelled")).title())
    with details_column:
        accords = " · ".join(
            str(name).title()
            for name, _ in sorted(
                row["main_accords_parsed"].items(),
                key=lambda item: float(item[1])
                if str(item[1]).replace(".", "", 1).isdigit()
                else 0,
                reverse=True,
            )
        )
        st.markdown(f"**Main accords**  \n{html.escape(accords) or 'Not listed'}")
        note_columns = (
            ("Top notes", "top_notes_parsed"),
            ("Heart notes", "middle_notes_parsed"),
            ("Base notes", "base_notes_parsed"),
        )
        for label, column in note_columns:
            st.markdown(f"**{label}**")
            render_note_chips(row[column], limit=20)
        description = str(row.get("description", "")).strip()
        if description:
            st.markdown("**Description**")
            st.write(description)


with st.sidebar:
    st.markdown('<p class="eyebrow">SCENT ATLAS</p>', unsafe_allow_html=True)
    st.markdown("### Fragrance intelligence")
    page = st.radio(
        "Navigate",
        [
            "Atelier",
            "Perfume library",
            "Fragrance request",
            "Note studio",
            "Ethics lab",
        ],
        label_visibility="collapsed",
    )
    if page in ("Atelier", "Perfume library"):
        st.divider()
        st.markdown("#### Refine the collection")
        available_genders = sorted(data["gender"].dropna().unique().tolist())
        selected_genders = st.multiselect(
            "Marketing category",
            available_genders,
            default=available_genders,
        )
        season = st.selectbox(
            "Seasonal affinity",
            ["Any season", "winter", "spring", "summer", "fall"],
        )
        minimum_season_score = st.slider(
            "Minimum affinity score",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
        )
        search = st.text_input(
            "Search perfumes, notes, descriptions",
            placeholder="Try amber, rose, citrus…",
        )
        st.caption("A compact, exploratory fragrance collection • 256 records")

if page in ("Atelier", "Perfume library"):
    filtered = data.loc[data["gender"].isin(selected_genders)].copy()
    if season != "Any season" or minimum_season_score:
        if season == "Any season":
            affinity = data["seasonal_ratings_parsed"].apply(
                lambda ratings: max(
                    (ratings.get(name, 0) for name in ("winter", "spring", "summer", "fall")),
                    default=0,
                )
            )
        else:
            affinity = data["seasonal_ratings_parsed"].apply(
                lambda ratings: ratings.get(season, 0)
            )
        filtered = filtered.loc[
            affinity.loc[filtered.index] >= minimum_season_score
        ]
    if search.strip():
        query = search.strip().lower()
        note_blob = filtered[
            ["top_notes_parsed", "middle_notes_parsed", "base_notes_parsed"]
        ].apply(lambda row: " ".join(note for values in row for note in values), axis=1)
        filtered = filtered.loc[
            filtered["search_blob"].str.contains(re.escape(query), na=False)
            | note_blob.str.contains(re.escape(query), na=False)
        ]
else:
    filtered = data.copy()

unique_note_count = len(
    {
        note
        for column in NOTE_COLUMNS.values()
        for values in data[f"{column}_parsed"]
        for note in values
    }
)


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">A data-led fragrance field guide</div>
          <h1>Find your next<br>olfactory signature.</h1>
          <p>Explore perfume families, discover note pyramids, and inspect how a small fragrance dataset behaves — with its limitations kept in view.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if page == "Atelier":
    render_hero()
    st.write("")
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Fragrances",
        f"{len(filtered):,}",
        help=f"{len(data):,} fragrances in the full collection",
    )
    metric_columns[1].metric("Distinct note labels", f"{unique_note_count:,}")
    metric_columns[2].metric("Marketing categories", f"{data['gender'].nunique()}")
    image_coverage = data["image_url"].notna().mean() * 100
    metric_columns[3].metric("Bottle image coverage", f"{image_coverage:.0f}%")

    st.write("")
    st.markdown("## A first impression")
    st.markdown(
        '<p class="small-muted">A few bottles from the current collection. Use the sidebar to narrow the full dashboard.</p>',
        unsafe_allow_html=True,
    )
    featured = filtered.drop_duplicates("title").head(3)
    if featured.empty:
        st.info("No fragrances match the current filters. Adjust the sidebar to continue.")
    else:
        cards = st.columns(3, gap="large")
        for card, (_, row) in zip(cards, featured.iterrows()):
            with card:
                with st.container(border=True):
                    render_image(row)
                    st.markdown(f"### {html.escape(str(row['title']))}")
                    st.caption(str(row.get("gender", "Unlabelled")).title())
                    render_note_chips(row["top_notes_parsed"] + row["middle_notes_parsed"])

    st.write("")
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.markdown("## Who is the collection marketed to?")
        gender_counts = filtered["gender"].value_counts().rename_axis("Category").reset_index(name="Fragrances")
        figure = px.pie(
            gender_counts,
            names="Category",
            values="Fragrances",
            hole=0.68,
            color_discrete_sequence=PALETTE,
        )
        figure.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(plotly_layout(figure), width="stretch")
    with right:
        st.markdown("## Notes that recur")
        note_rows = []
        for layer, column in NOTE_COLUMNS.items():
            note_rows.extend(
                {"Note": note.title(), "Layer": layer, "Mentions": count}
                for note, count in note_counts(filtered, column).most_common(8)
            )
        if note_rows:
            figure = px.bar(
                pd.DataFrame(note_rows),
                x="Mentions",
                y="Note",
                color="Layer",
                facet_col="Layer",
                facet_col_spacing=0.08,
                orientation="h",
                color_discrete_sequence=PALETTE,
            )
            figure.update_layout(showlegend=False, height=440)
            figure.update_yaxes(matches=None, categoryorder="total ascending")
            st.plotly_chart(plotly_layout(figure), width="stretch")
        else:
            st.info("No notes match the current filters.")

    st.write("")
    col_accord, col_value = st.columns(2, gap="large")
    with col_accord:
        st.markdown("## The accord palette")
        means = accord_means(filtered).head(12).sort_values()
        if not means.empty:
            figure = px.bar(
                x=means.values,
                y=[str(name).title() for name in means.index],
                orientation="h",
                labels={"x": "Mean accord strength", "y": ""},
                color=means.values,
                color_continuous_scale=CONTINUOUS_PALETTE,
            )
            st.plotly_chart(plotly_layout(figure), width="stretch")
    with col_value:
        st.markdown("## Value perception")
        value_rows = []
        for gender, group in filtered.groupby("gender"):
            share = group["price_ratings_parsed"].apply(price_value_share).mean()
            value_rows.append({"Category": gender.title(), "Positive value votes": share})
        if value_rows:
            figure = px.bar(
                pd.DataFrame(value_rows),
                x="Category",
                y="Positive value votes",
                color="Category",
                color_discrete_sequence=PALETTE,
                range_y=[0, 1],
            )
            figure.update_yaxes(tickformat=".0%")
            st.plotly_chart(plotly_layout(figure), width="stretch")

elif page == "Perfume library":
    st.markdown('<p class="eyebrow">THE COLLECTION</p>', unsafe_allow_html=True)
    st.title("Perfume library")
    st.markdown(
        '<p class="small-muted">Browse the catalog by image, marketed category, accords, and note pyramid.</p>',
        unsafe_allow_html=True,
    )
    visible_rows = filtered.drop_duplicates("title")
    st.caption(f"Showing all {len(visible_rows)} matching perfumes")
    cards = st.columns(3, gap="large")
    for index, (_, row) in enumerate(visible_rows.iterrows()):
        with cards[index % 3]:
            with st.container(border=True):
                render_image(row)
                st.markdown(f"### {html.escape(str(row['title']))}")
                st.caption(str(row.get("gender", "Unlabelled")).title())
                accord_text = " · ".join(
                    str(name).title()
                    for name, _ in sorted(
                        row["main_accords_parsed"].items(),
                        key=lambda item: float(item[1]) if str(item[1]).replace(".", "", 1).isdigit() else 0,
                        reverse=True,
                    )[:4]
                )
                st.markdown(f"**Accords**  \n{html.escape(accord_text) or 'Not listed'}")
                if st.button(
                    "Open scent profile",
                    key=f"open-profile-{index}",
                    use_container_width=True,
                ):
                    show_scent_profile(str(row["title"]))

elif page == "Fragrance request":
    render_fragrance_request()

elif page == "Note studio":
    st.markdown('<p class="eyebrow">MODEL PLAYGROUND</p>', unsafe_allow_html=True)
    st.title("Build a note pyramid")
    st.markdown(
        "Start from a perfume in the collection, edit its description and accords, then ask the exploratory model for one note per layer."
    )
    st.warning(
        "This is a small-data prototype, not a validated recommendation engine. It predicts one note for each layer from only 256 perfume records."
    )
    available_titles = data["title"].dropna().astype(str).drop_duplicates().tolist()
    with st.form("note_prediction"):
        selected_title = st.selectbox("Start with a perfume", available_titles)
        sample = data.loc[data["title"] == selected_title].iloc[0]
        description = st.text_area(
            "Fragrance description",
            value=str(sample.get("description", ""))[:2500],
            height=170,
        )
        current_accords = dict(sample["main_accords_parsed"])
        strongest_accords = sorted(
            current_accords.items(),
            key=lambda item: float(item[1]) if str(item[1]).replace(".", "", 1).isdigit() else 0,
            reverse=True,
        )[:6]
        edited_accords = current_accords.copy()
        slider_columns = st.columns(3)
        for index, (name, value) in enumerate(strongest_accords):
            try:
                default_value = float(value)
            except (TypeError, ValueError):
                default_value = 0.0
            edited_accords[name] = slider_columns[index % 3].slider(
                str(name).title(),
                min_value=0.0,
                max_value=10.0,
                value=float(np.clip(default_value, 0, 10)),
                step=0.1,
                key=f"accord-{selected_title}-{name}",
            )
        submitted = st.form_submit_button("Generate note pyramid")
    if submitted:
        with st.spinner("Reading the description and accord profile…"):
            fitted_model = fit_note_models(csv_content)
            predictions = predict_notes(description, edited_accords, fitted_model)
        result_columns = st.columns(3, gap="large")
        for column, (layer, note) in zip(result_columns, predictions.items()):
            with column:
                with st.container(border=True):
                    st.markdown(f'<p class="eyebrow">{html.escape(layer)}</p>', unsafe_allow_html=True)
                    st.markdown(f"## {html.escape(note.title())}")
        st.caption("The model returns its highest-scoring supported note for each layer; confidence is not shown as a calibrated probability.")

elif page == "Ethics lab":
    st.markdown('<p class="eyebrow">RESPONSIBLE MODEL REVIEW</p>', unsafe_allow_html=True)
    st.title("Fairness & limitations")
    st.markdown("### Dataset analysis")
    st.caption(
        "Descriptive results for the full perfume dataset, grouped by marketing category."
    )

    gender_order = ["for men", "for women", "unisex"]
    balance = (
        data.groupby("gender")
        .agg(sample_count=("title", "count"))
        .reindex(gender_order)
    )
    balance["share_percent"] = balance["sample_count"] / len(data) * 100
    balance = balance[["sample_count", "share_percent"]].round(3)

    gender_perception = data.assign(
        crowd_male_ratio=data["gender_ratings_parsed"].apply(crowd_male_ratio)
    ).groupby("gender")["crowd_male_ratio"].describe().reindex(gender_order).round(3)

    pricing = data.assign(
        good_value=data["price_ratings_parsed"].apply(good_value_label)
    ).groupby("gender").agg(
        share_percent=("title", lambda titles: titles.count() / len(data) * 100),
        correct_price_rate=("good_value", "mean"),
    ).reindex(gender_order).round(3)

    overall_note_counts: Counter = Counter()
    category_note_counts: dict[str, Counter] = {}
    note_columns = [f"{column}_parsed" for column in NOTE_COLUMNS.values()]
    for row in data.itertuples(index=False):
        notes = [
            note
            for column in note_columns
            for note in getattr(row, column)
        ]
        overall_note_counts.update(notes)
        category_note_counts.setdefault(row.gender, Counter()).update(notes)
    all_notes = set(overall_note_counts)
    note_rows = [
        {"Marketing category": "All", "Note": note.title(), "Mentions": count}
        for note, count in overall_note_counts.most_common(5)
    ]
    for category in gender_order:
        note_rows.extend(
            {
                "Marketing category": category.title(),
                "Note": note.title(),
                "Mentions": count,
            }
            for note, count in category_note_counts.get(category, Counter()).most_common(5)
        )

    st.markdown("#### Dataset balance")
    st.dataframe(
        style_table(balance, {"share_percent": "{:.3f}"}),
        width="stretch",
    )

    st.markdown("#### Crowd gender perception")
    st.dataframe(
        style_table(gender_perception, "{:.3f}"),
        width="stretch",
    )
    st.caption(
        "Crowd male ratio = male and more-male votes divided by all votes, counting unisex votes as half. "
        "This is a skew measure, not a match score for each marketing label."
    )

    st.markdown("#### Perceived price fairness")
    st.dataframe(
        style_table(
            pricing,
            {"share_percent": "{:.3f}", "correct_price_rate": "{:.3f}"},
        ),
        width="stretch",
    )
    st.caption(
        "A perfume is marked as fairly priced when ok, good-value, and great-value votes "
        "outnumber overpriced and way-overpriced votes."
    )

    st.markdown("#### Most cited scent notes")
    st.metric("Unique notes", f"{len(all_notes):,}")
    st.dataframe(
        style_table(pd.DataFrame(note_rows)),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Mentions are counted across top, heart, and base notes; note spellings are normalized "
        "before counting."
    )

    st.markdown("### Catalog lookup fairness audit")
    st.markdown(
        "Inspect group-level error and selection gaps for a catalog-title lookup model. These metrics are a demonstration, not a claim about a deployed system."
    )
    st.warning(
        "Every source title is already in the catalog. To create both classes, this demo generates synthetic near-miss titles by replacing a word. Results may reflect that generation rule and must not be interpreted as real-world catalog coverage."
    )
    audit = fit_catalog_audit(csv_content)
    sweep = threshold_sweep(audit)
    threshold = st.slider(
        "Catalog-positive threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
    )
    selected = sweep.iloc[(sweep["Threshold"] - threshold).abs().argmin()]
    summary_columns = st.columns(4)
    summary_columns[0].metric("Demographic parity", f"{selected['Demographic parity']:.1%}")
    summary_columns[1].metric("Equal opportunity · TPR", f"{selected['Equal opportunity / TPR']:.1%}")
    summary_columns[2].metric("Equalized odds · FPR", f"{selected['Equalized odds / FPR']:.1%}")
    ppv = selected["Predictive parity / PPV"]
    summary_columns[3].metric("Predictive parity · PPV", f"{ppv:.1%}" if pd.notna(ppv) else "Undefined")

    predicted = (audit["scores"] >= threshold).astype(int)
    gaps, rates = group_fairness_gaps(audit["labels"], predicted, audit["groups"])
    st.markdown("### Group rates")
    rate_table = pd.DataFrame(rates).T.rename_axis("Marketing category")
    st.dataframe(style_table(rate_table, "{:.1%}"), width="stretch")
    st.caption(
        "Demographic parity is the selection-rate gap. Equalized odds is shown as separate TPR and FPR gaps. PPV is precision among predicted catalog matches. Unisex rows are excluded from men/women parity comparisons."
    )

    st.markdown("### Where the trade-offs appear")
    left, right = st.columns(2, gap="large")
    with left:
        figure = go.Figure()
        for metric, color in [
            ("Demographic parity", PALETTE[0]),
            ("Predictive parity / PPV", PALETTE[1]),
            ("Equal opportunity / TPR", PALETTE[2]),
            ("Equalized odds / FPR", PALETTE[4]),
        ]:
            figure.add_trace(
                go.Scatter(
                    x=sweep["Threshold"],
                    y=sweep[metric],
                    mode="lines",
                    name=metric,
                    line={"color": color, "width": 2},
                )
            )
        figure.add_vline(x=threshold, line_dash="dash", line_color=PALETTE[3])
        figure.update_layout(
            title="Observed catalog-model gaps by threshold",
            xaxis_title="Threshold",
            yaxis_title="Absolute gap",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(plotly_layout(figure), width="stretch")
    with right:
        illustration = conceptual_tradeoff()
        figure = px.scatter(
            illustration,
            x="Demographic parity gap",
            y="Predictive parity gap",
            color="Move toward DP parity",
            color_continuous_scale=CONTINUOUS_PALETTE,
            hover_data={"Move toward DP parity": ":.0%"},
        )
        figure.add_trace(
            go.Scatter(
                x=illustration["Demographic parity gap"],
                y=illustration["Predictive parity gap"],
                mode="lines",
                line={"color": PALETTE[2], "width": 1},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.update_layout(
            title="Illustration with unequal base rates",
            xaxis_title="Demographic parity gap",
            yaxis_title="Predictive parity (PPV) gap",
            xaxis_tickformat=".0%",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(plotly_layout(figure), width="stretch")
    st.caption(
        "The right-hand chart is a separate calibrated-score simulation with unequal base rates; it illustrates a general incompatibility, not a result measured from this perfume sample. Under special conditions, such as equal base rates or perfect prediction, the metrics can align."
    )

    st.markdown("### Accuracy–fairness frontier")
    valid_sweep = sweep.dropna(subset=["Accuracy", "Mean defined fairness gap"]).copy()
    valid_sweep["Pareto"] = pareto_mask(valid_sweep.reset_index(drop=True))
    figure = px.scatter(
        valid_sweep,
        x="Mean defined fairness gap",
        y="Accuracy",
        color="Threshold",
        color_continuous_scale=CONTINUOUS_PALETTE,
        hover_data=["Threshold"],
    )
    frontier = valid_sweep.loc[valid_sweep["Pareto"]].sort_values("Mean defined fairness gap")
    figure.add_trace(
        go.Scatter(
            x=frontier["Mean defined fairness gap"],
            y=frontier["Accuracy"],
            mode="lines+markers",
            name="Pareto frontier",
            line={"color": PALETTE[4], "width": 3},
        )
    )
    figure.update_layout(
        title="Accuracy vs. mean defined fairness gap",
        xaxis_title="Mean absolute gap (lower is better)",
        yaxis_title="Accuracy (higher is better)",
        yaxis_tickformat=".0%",
    )
    st.plotly_chart(plotly_layout(figure), width="stretch")
    st.caption(
        f"Audit contains {audit['candidate_count']:,} original and synthetic candidate rows. The title lookup classifier is split by source title to keep each title and its near-miss in one partition."
    )
