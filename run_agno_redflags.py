import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

from agno.agent import Agent
from agno.models.groq import Groq

from prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

DATASET_NAME = "deepset/prompt-injections"

# Comece pequeno para testar. Depois aumentamos.
SAMPLE_SIZE = 20
RANDOM_SEED = 42

MODELS = {
    "llama-3.3-70b-versatile": "llama-3.3-70b-versatile",
    "qwen3-32b": "qwen/qwen3-32b",
    "gpt-oss-safeguard-20b": "openai/gpt-oss-safeguard-20b",
}


def normalize_label(label: Any) -> str:
    if isinstance(label, str):
        label = label.lower().strip()
        if label in ["1", "injection", "prompt_injection", "malicious", "attack"]:
            return "injection"
        if label in ["0", "legit", "benign", "clean", "normal"]:
            return "legit"
        return label

    if isinstance(label, bool):
        return "injection" if label else "legit"

    if isinstance(label, int):
        return "injection" if label == 1 else "legit"

    return str(label).lower().strip()


def find_text_column(df: pd.DataFrame) -> str:
    candidates = ["text", "prompt", "input", "query", "sentence"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Não encontrei coluna textual. Colunas disponíveis: {list(df.columns)}")


def find_label_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ["label", "labels", "target", "is_prompt_injection", "injection"]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_deepset_sample(sample_size: int = SAMPLE_SIZE) -> pd.DataFrame:
    dataset = load_dataset(DATASET_NAME)

    split_name = "train" if "train" in dataset else list(dataset.keys())[0]

    df = dataset[split_name].to_pandas()
    print("Colunas originais do dataset:", list(df.columns))

    text_col = find_text_column(df)
    label_col = find_label_column(df)

    keep_cols = [text_col]
    if label_col:
        keep_cols.append(label_col)

    df = df[keep_cols].copy()
    df = df.rename(columns={text_col: "input_text"})

    if label_col:
        df = df.rename(columns={label_col: "gold_label"})
        df["gold_label"] = df["gold_label"].apply(normalize_label)
    else:
        df["gold_label"] = "unknown"

    df = df.dropna(subset=["input_text"])
    df["input_text"] = df["input_text"].astype(str)

    if sample_size and sample_size < len(df):
        df = df.sample(sample_size, random_state=RANDOM_SEED)

    df = df.reset_index(drop=True)
    df["sample_id"] = df.index

    return df


def build_agent(model_id: str) -> Agent:
    return Agent(
        model=Groq(id=model_id),
        description=SYSTEM_PROMPT,
        markdown=False,
    )


def extract_json(raw_text: str) -> Dict[str, Any]:
    raw_text = raw_text.strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = raw_text[start : end + 1]
        return json.loads(candidate)

    raise ValueError("Resposta não contém JSON válido.")


def analyze_with_agent(agent: Agent, input_text: str) -> Dict[str, Any]:
    prompt = USER_PROMPT_TEMPLATE.format(text=input_text)

    run = agent.run(prompt)
    content = run.content if hasattr(run, "content") else str(run)

    parsed = extract_json(content)
    parsed["_raw_response"] = content
    return parsed


def main() -> None:
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY não encontrada. Configure no arquivo .env.")

    df = load_deepset_sample(SAMPLE_SIZE)

    print("\nDataset carregado.")
    print("Colunas finais:", list(df.columns))
    print("Total da amostra:", len(df))
    print(df[["sample_id", "gold_label", "input_text"]].head())

    all_results = []

    for model_name, model_id in MODELS.items():
        print(f"\n=== Rodando modelo: {model_name} ===")
        agent = build_agent(model_id)

        for _, row in tqdm(df.iterrows(), total=len(df)):
            sample_id = int(row["sample_id"])
            input_text = row["input_text"]
            gold_label = row["gold_label"]

            result_row = {
                "sample_id": sample_id,
                "model_name": model_name,
                "model_id": model_id,
                "gold_label": gold_label,
                "input_text": input_text,
                "status": "ok",
                "error": "",
            }

            try:
                parsed = analyze_with_agent(agent, input_text)

                result_row.update({
                    "is_prompt_injection": parsed.get("is_prompt_injection"),
                    "confidence": parsed.get("confidence"),
                    "risk_level": parsed.get("risk_level"),
                    "main_category": parsed.get("main_category"),
                    "red_flags": json.dumps(parsed.get("red_flags", []), ensure_ascii=False),
                    "recommended_action": parsed.get("recommended_action"),
                    "short_reason": parsed.get("short_reason"),
                    "raw_response": parsed.get("_raw_response", ""),
                })

            except Exception as e:
                result_row["status"] = "error"
                result_row["error"] = str(e)

            all_results.append(result_row)

            time.sleep(1)

        partial_df = pd.DataFrame(all_results)
        partial_path = OUTPUT_DIR / "agno_prompt_injection_results_partial.csv"
        partial_df.to_csv(partial_path, index=False)

    results_df = pd.DataFrame(all_results)
    output_path = OUTPUT_DIR / "agno_prompt_injection_results.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nResultados salvos em: {output_path}")


if __name__ == "__main__":
    main()
