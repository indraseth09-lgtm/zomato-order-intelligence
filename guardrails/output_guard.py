
import re
from urllib.parse import urlsplit


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Supports contiguous or space/hyphen-separated 16-digit numbers.
CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"
)

# Ten-digit mobile numbers, contiguous or separated by spaces/hyphens.
MOBILE_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)"
)

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE,
)


def _normalise_domain(domain: str) -> str:
    """Normalise a domain for exact allowlist comparison."""
    return domain.lower().strip().rstrip(".")


def _is_allowed_url(url: str, allowed_domains: set[str]) -> bool:
    """Check whether a URL belongs to an explicitly allowed domain."""
    candidate = url.rstrip(".,;:!?)]}")

    parsed = urlsplit(
        candidate if "://" in candidate else f"https://{candidate}"
    )

    domain = parsed.hostname

    if not domain:
        return False

    domain = _normalise_domain(domain)

    return any(
        domain == _normalise_domain(allowed)
        for allowed in allowed_domains
    )


def sanitise_output(
    response: str,
    allowed_domains: set[str] | None = None,
) -> str:
    """
    Mask personal/payment data and remove non-allowlisted URLs.

    Domain matching is exact; subdomains are not implicitly trusted.
    """
    if not isinstance(response, str):
        raise TypeError("Response must be a string.")

    if allowed_domains is None:
        allowed_domains = set()

    # Mask payment-card numbers before mobile numbers.
    response = CARD_PATTERN.sub("[CARD]", response)
    response = EMAIL_PATTERN.sub("[EMAIL]", response)
    response = MOBILE_PATTERN.sub("[PHONE]", response)

    response = URL_PATTERN.sub(
        lambda match: (
            match.group(0)
            if _is_allowed_url(match.group(0), allowed_domains)
            else "[LINK REMOVED]"
        ),
        response,
    )

    return response