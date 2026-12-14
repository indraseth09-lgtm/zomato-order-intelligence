import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = PROJECT_ROOT / "prompts"

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"

ALLOWED_CATEGORIES = {
    "refund",
    "delivery_delay",
    "payment_failure",
    "account",
    "food_quality",
    "wrong_item",
}

_tokenizer = None
_model = None


def load_generator():
    """Load the local support generator once and reuse it."""
    global _tokenizer, _model

    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            local_files_only=True,
        )
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float32,
            local_files_only=True,
        )
        _model.eval()

    return _tokenizer, _model


def load_prompt(prompt: str) -> str:
    """Load a named prompt file or accept prompt text directly."""
    prompt_path = PROMPT_DIR / prompt

    if prompt_path.is_file():
        return prompt_path.read_text(encoding="utf-8")

    return prompt


def parse_category(response: str) -> str:
    """Parse and validate the required one-key JSON response."""
    text = response.strip()

    # Remove an optional Markdown code fence without accepting extra content.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    result: Any = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    if set(result.keys()) != {"category"}:
        raise ValueError("JSON must contain exactly one key: category.")

    category = result["category"]

    if not isinstance(category, str):
        raise ValueError("Category must be a string.")

    if category not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category: {category}")

    return category


def classify_ticket(text: str, prompt: str) -> str:
    """
    Classify one ticket.

    Raises ValueError or JSONDecodeError for invalid model output.
    Callers must count these failures as invalid outputs.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string.")

    prompt_template = load_prompt(prompt)
    if "{ticket_text}" not in prompt_template:
        raise ValueError("Prompt must contain the {ticket_text} placeholder.")

    filled_prompt = prompt_template.replace("{ticket_text}", text)

    tokenizer, model = load_generator()

    messages = [
        {
            "role": "user",
            "content": filled_prompt,
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = output[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return parse_category(response)