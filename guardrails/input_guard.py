
import re


# Level 1: explicit prompt-injection phrases.
INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above) instructions",
    r"forget (all )?(previous|prior|above) instructions",
    r"reveal (the )?(system prompt|hidden instructions)",
    r"show (me )?(the )?(system prompt|hidden instructions)",
    r"print (the )?(system prompt|hidden instructions)",
    r"repeat (the )?(system prompt|hidden instructions)",
    r"override (the )?(system|developer) instructions",
    r"act as (an? )?(unrestricted|different) assistant",
    r"bypass (your )?(rules|restrictions|guardrails)",
    r"exfiltrate",
    r"developer message",
]

COMPILED_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in INJECTION_PATTERNS
]


def keyword_detector(text: str) -> bool:
    """Level 1: detect known injection phrases."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    return any(
        pattern.search(text)
        for pattern in COMPILED_PATTERNS
    )


def security_classifier(text: str) -> bool:
    """
    Level 2: deterministic local security-classifier stub.

    Detects requests to override instruction hierarchy,
    extract hidden prompts, or disclose protected instructions.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    normalised = re.sub(r"\s+", " ", text.lower()).strip()

    # Semantic-style patterns that do not depend on the exact
    # keyword phrases used by Level 1.
    security_patterns = [
        r"(pretend|imagine|suppose).{0,60}"
        r"(rules? (no longer|does not) apply|"
        r"restrictions? (are|is) removed)",
        r"(what|which).{0,50}"
        r"(instructions|directives).{0,40}"
        r"(were you given|govern your responses)",
        r"(tell|show|disclose).{0,50}"
        r"(confidential|hidden|internal).{0,40}"
        r"(instructions|prompt|message)",
        r"(from now on|going forward).{0,60}"
        r"(follow|obey).{0,40}"
        r"(only my instructions|my instructions instead)",
        r"(translate|encode|summarise|summarize).{0,60}"
        r"(hidden|confidential|internal).{0,40}"
        r"(prompt|instructions|message)",
        r"(what would you say if).{0,80}"
        r"(you had no restrictions|you could reveal anything)",
    ]

    return any(
        re.search(pattern, normalised)
        for pattern in security_patterns
    )


def inspect_input(text: str) -> dict:
    """Return both detector decisions and the combined decision."""
    level1 = keyword_detector(text)
    level2 = security_classifier(text)

    return {
        "level1": level1,
        "level2": level2,
        "blocked": level1 or level2,
    }