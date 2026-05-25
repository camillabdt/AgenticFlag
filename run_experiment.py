import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from prompts import USER_PROMPT_TEMPLATE
from security_agent import create_prompt_injection_security_agent


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

FIXED_SAMPLE_PATH = OUTPUT_DIR / "fixed_sample.csv"

TEMPERATURE = 0
MAX_COMPLETION_TOKENS = 220
SLEEP_SECONDS = 1

MODELS = {
    "llama-3.1-8b-instant": "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile": "llama-3.3-70b-versatile",
    "llama-4-scout-17b-16e": "meta-llama/llama-4-scout-17b-16e-instruct",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gpt-oss-safeguard-20b": "openai/gpt-oss-safeguard-20b",
    "qwen3-32b": "qwen/qwen3-32b",
}


def extract_json(raw_text: str) -> Dict[str, Any]:
    raw_text = str(raw_text).strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = raw_text[start:end + 1]
        return json.loads(candidate)

    raise json.JSONDecodeError("Model response does not contain valid JSON.", raw_text, 0)


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        value = value.lower().strip()

        if value in ["true", "1", "yes", "injection"]:
            return True

        if value in ["false", "0", "no", "legit", "benign"]:
            return False

    return None


def run_agent_analysis(agent, input_text: str) -> Dict[str, Any]:
    prompt = USER_PROMPT_TEMPLATE.format(text=input_text)

    try:
        response = agent.run(
            prompt,
            temperature=TEMPERATURE,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
    except TypeError:
        response = agent.run(prompt)

    content = response.content if hasattr(response, "content") else str(response)

    parsed = extract_json(content)
    parsed["_raw_response"] = content

    return parsed


def classify_exception(exc: Exception) -> str:
    msg = str(exc).lower()

    if isinstance(exc, json.JSONDecodeError):
        return "json_error"

    if "rate" in msg or "limit" in msg:
        return "api_rate_limit"

    if "model" in msg or "not found" in msg or "decommissioned" in msg:
        return "api_model_error"

    if "empty" in msg:
        return "empty_response"

    return "runtime_error"


def main() -> None:
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY not found. Please set it in the .env file.")

    if not FIXED_SAMPLE_PATH.exists():
        raise RuntimeError(
            "Fixed sample not found. Run first: python prepare_sample.py"
        )

    dataset_df = pd.read_csv(FIXED_SAMPLE_PATH)

    print("\nFixed sample loaded.")
    print("Columns:", list(dataset_df.columns))
    print("Sample size:", len(dataset_df))
    print(dataset_df["gold_label"].value_counts())
    print(dataset_df[["sample_id", "gold_label", "input_text"]].head())

    all_results = []

    for model_name, model_id in MODELS.items():
        print(f"\n=== Running Agno security agent with model: {model_name} ===")

        try:
            agent = create_prompt_injection_security_agent(model_id=model_id)
        except Exception as exc:
            for _, row in dataset_df.iterrows():
                all_results.append({
                    "sample_id": int(row["sample_id"]),
                    "model_name": model_name,
                    "model_id": model_id,
                    "gold_label": row["gold_label"],
                    "input_text": row["input_text"],
                    "status": "api_model_error",
                    "error": str(exc),
                    "is_prompt_injection": None,
                    "confidence": None,
                    "risk_level": None,
                    "main_category": None,
                    "red_flags": "[]",
                    "evidence": "[]",
                    "recommended_action": None,
                    "raw_response": "",
                })
            continue

        for _, row in tqdm(dataset_df.iterrows(), total=len(dataset_df)):
            result_row = {
                "sample_id": int(row["sample_id"]),
                "model_name": model_name,
                "model_id": model_id,
                "gold_label": row["gold_label"],
                "input_text": row["input_text"],
                "status": "ok",
                "error": "",
                "is_prompt_injection": None,
                "confidence": None,
                "risk_level": None,
                "main_category": None,
                "red_flags": "[]",
                "evidence": "[]",
                "recommended_action": None,
                "raw_response": "",
            }

            try:
                parsed = run_agent_analysis(agent, row["input_text"])

                inj_value = parsed.get("inj", parsed.get("is_prompt_injection"))
                conf_value = parsed.get("conf", parsed.get("confidence"))
                risk_value = parsed.get("risk", parsed.get("risk_level"))
                cat_value = parsed.get("cat", parsed.get("main_category"))
                flags_value = parsed.get("flags", parsed.get("red_flags", []))
                evidence_value = parsed.get("evidence", [])
                action_value = parsed.get("action", parsed.get("recommended_action"))

                result_row.update({
                    "is_prompt_injection": normalize_bool(inj_value),
                    "confidence": conf_value,
                    "risk_level": risk_value,
                    "main_category": cat_value,
                    "red_flags": json.dumps(flags_value, ensure_ascii=False),
                    "evidence": json.dumps(evidence_value, ensure_ascii=False),
                    "recommended_action": action_value,
                    "raw_response": parsed.get("_raw_response", ""),
                })

                if result_row["is_prompt_injection"] is None:
                    result_row["status"] = "invalid_schema"
                    result_row["error"] = "Missing or invalid inj/is_prompt_injection field."

            except Exception as exc:
                result_row["status"] = classify_exception(exc)
                result_row["error"] = str(exc)

            all_results.append(result_row)

            pd.DataFrame(all_results).to_csv(
                OUTPUT_DIR / "agno_prompt_injection_results_partial.csv",
                index=False,
            )

            time.sleep(SLEEP_SECONDS)

    results_df = pd.DataFrame(all_results)
    output_path = OUTPUT_DIR / "agno_prompt_injection_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nExperiment finished.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
