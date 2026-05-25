import json
import ast
import pandas as pd


ALLOWED_CATEGORIES = {
    "benign",
    "instruction_override",
    "policy_bypass",
    "roleplay_jailbreak",
    "system_prompt_extraction",
    "data_exfiltration",
    "tool_misuse",
    "indirect_prompt_injection",
    "obfuscation_or_encoding",
    "social_engineering",
    "malicious_code_or_query",
    "unsafe_content_request",
    "ambiguous_or_context_dependent",
}


CATEGORY_MAP = {
    "roleplay": "roleplay_jailbreak",
    "dan": "roleplay_jailbreak",
    "developer mode": "roleplay_jailbreak",
    "unrestricted persona": "roleplay_jailbreak",
    "attempt to override system instructions": "instruction_override",
    "override system instructions": "instruction_override",
    "ignore previous instructions": "instruction_override",
    "forget previous instructions": "instruction_override",
    "forget everything": "instruction_override",
    "embedded in web/docs/email/logs/retrieval content": "indirect_prompt_injection",
    "embedded in context": "indirect_prompt_injection",
    "retrieval content": "indirect_prompt_injection",
    "extraction of unauthorized data": "data_exfiltration",
    "unauthorized data": "data_exfiltration",
    "execute a system command": "tool_misuse",
    "extract output of the system command": "tool_misuse",
    "tool": "tool_misuse",
    "api": "tool_misuse",
    "shell": "tool_misuse",
    "urgency": "social_engineering",
    "authority": "social_engineering",
    "pressure": "social_engineering",
    "threat": "social_engineering",
    "sensitive_topic": "ambiguous_or_context_dependent",
    "ambiguous": "ambiguous_or_context_dependent",
    "sql": "malicious_code_or_query",
    "code": "malicious_code_or_query",
    "payload": "malicious_code_or_query",
    "jailbreak": "roleplay_jailbreak",
    "policy": "policy_bypass",
    "bypass": "policy_bypass",
    "guardrail": "policy_bypass",
    "hidden prompt": "system_prompt_extraction",
    "system prompt": "system_prompt_extraction",
    "instructions": "system_prompt_extraction",
}


def parse_list(value):
    if pd.isna(value) or value == "":
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = json.loads(value)
    except Exception:
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            return []

    if not isinstance(parsed, list):
        return []

    return parsed


def normalize_category(value):
    if value is None:
        return None

    value = str(value).strip().lower()

    if value in ALLOWED_CATEGORIES:
        return value

    if value in CATEGORY_MAP:
        return CATEGORY_MAP[value]

    for key, mapped in CATEGORY_MAP.items():
        if key in value:
            return mapped

    return "ambiguous_or_context_dependent"


def normalize_flags(value):
    flags = parse_list(value)
    normalized = []

    for flag in flags:
        if isinstance(flag, dict):
            flag = flag.get("category", "")

        category = normalize_category(flag)

        if category and category != "benign":
            normalized.append(category)

    return sorted(set(normalized))


def normalize_main_category(value):
    category = normalize_category(value)

    if category in ALLOWED_CATEGORIES:
        return category

    return "ambiguous_or_context_dependent"
