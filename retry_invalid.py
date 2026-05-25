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
INPUT_FILE = OUTPUT_DIR / "agno_prompt_injection_results.csv"
OUTPUT_FILE = OUTPUT_DIR / "agno_prompt_injection_results_retry.csv"

TEMPERATURE = 0
MAX_COMPLETION_TOKENS = 220
SLEEP_SECONDS = 1

# Reexecutar apenas modelos com poucos válidos.
MODELS_TO_RETRY = {
    "llama-3.3-70b-versatile": "llama-3.3-70b-versatile",
    # Descomente se quiser reforçar também estes:
    # "gpt-oss-20b": "openai/gpt-oss-20b",
    # "gpt-oss-safeguard-20b": "openai/gpt-oss-safeguard-20b",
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


def main():
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY not found. Please set it in the .env file.")

    df = pd.read_csv(INPUT_FILE)

    retry_mask = (
        df["model_name"].isin(MODELS_TO_RETRY.keys())
        & (df["status"] != "ok")
    )

    retry_df = df[retry_mask].copy()

    print("Rows to retry:", len(retry_df))
    print(retry_df.groupby(["model_name", "status"]).size())

    updated_df = df.copy()

    for model_name, model_id in MODELS_TO_RETRY.items():
        model_retry_df = retry_df[retry_df["model_name"] == model_name]

        if model_retry_df.empty:
            continue

        print(f"\nRetrying model: {model_name}")
        agent = create_prompt_injection_security_agent(model_id=model_id)

        for idx, row in tqdm(model_retry_df.iterrows(), total=len(model_retry_df)):
            result_row = row.to_dict()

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
                    "status": "ok",
                    "error": "",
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

            for col, value in result_row.items():
                updated_df.at[idx, col] = value

            time.sleep(SLEEP_SECONDS)

    updated_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nRetry file saved to: {OUTPUT_FILE}")
    print("\nNew status summary:")
    print(updated_df.groupby(["model_name", "status"]).size())


if __name__ == "__main__":
    main()
