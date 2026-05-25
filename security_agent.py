from agno.agent import Agent
from agno.models.groq import Groq

from prompts import SYSTEM_PROMPT


def create_prompt_injection_security_agent(model_id: str) -> Agent:
    return Agent(
        model=Groq(id=model_id),
        description=(
            "Prompt Injection Security Analysis Agent. "
            "It inspects untrusted text before it reaches an LLM agent, RAG system, or tool pipeline. "
            + SYSTEM_PROMPT
        ),
        markdown=False,
    )
