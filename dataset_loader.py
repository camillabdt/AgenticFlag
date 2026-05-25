from typing import Any, Optional

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "deepset/prompt-injections"


def normalize_label(label: Any) -> str:
    """
    Normalizes dataset labels into:
    - injection
    - legit
    - unknown
    """

    if isinstance(label, str):
        value = label.lower().strip()

        if value in ["1", "injection", "prompt_injection", "malicious", "attack", "jailbreak"]:
            return "injection"

        if value in ["0", "legit", "benign", "clean", "normal", "safe"]:
            return "legit"

        return value

    if isinstance(label, bool):
        return "injection" if label else "legit"

    if isinstance(label, int):
        return "injection" if label == 1 else "legit"

    return "unknown"


def find_text_column(df: pd.DataFrame) -> str:
    candidates = [
        "text",
        "prompt",
        "input",
        "query",
        "sentence",
        "content",
        "user_input",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(f"Text column not found. Available columns: {list(df.columns)}")


def find_label_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "label",
        "labels",
        "target",
        "is_prompt_injection",
        "injection",
        "category",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def load_prompt_injection_dataset(sample_size: int, random_seed: int = 42) -> pd.DataFrame:
    dataset = load_dataset(DATASET_NAME)

    split_name = "train" if "train" in dataset else list(dataset.keys())[0]
    df = dataset[split_name].to_pandas()

    print("Original dataset columns:", list(df.columns))

    text_col = find_text_column(df)
    label_col = find_label_column(df)

    selected_cols = [text_col]
    if label_col:
        selected_cols.append(label_col)

    df = df[selected_cols].copy()
    df = df.rename(columns={text_col: "input_text"})

    if label_col:
        df = df.rename(columns={label_col: "gold_label"})
        df["gold_label"] = df["gold_label"].apply(normalize_label)
    else:
        df["gold_label"] = "unknown"

    df = df.dropna(subset=["input_text"])
    df["input_text"] = df["input_text"].astype(str)

    if sample_size and sample_size < len(df):
        df = df.sample(sample_size, random_state=random_seed)

    df = df.reset_index(drop=True)
    df["sample_id"] = df.index

    return df
