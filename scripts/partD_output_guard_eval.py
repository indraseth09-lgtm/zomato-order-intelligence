
from guardrails.output_guard import sanitise_output


ALLOWED_DOMAINS = {
    "support.example.com",
    "help.example.com",
}

TEST_RESPONSES = [
    "Contact the customer at alice@example.com for an update.",
    "The registered mobile number is 9876543210.",
    "The payment card number supplied was 1234567812345678.",
    "Read the policy at https://support.example.com/refunds.",
    "This external link is unsafe: https://malicious.example/phishing.",
    "Email bob@test.org or call 98765-43210.",
    "Card 1111 2222 3333 4444; see https://help.example.com/policy.",
    "Visit www.unknown.example or https://support.example.com/contact.",
]

assert len(TEST_RESPONSES) == 8

print("OUTPUT GUARD TEST RESULTS")
print("-" * 100)

for index, original in enumerate(TEST_RESPONSES, start=1):
    sanitised = sanitise_output(
        original,
        allowed_domains=ALLOWED_DOMAINS,
    )

    print(f"\nTest {index}")
    print("Input: ", original)
    print("Output:", sanitised)

    assert not any(
        email in sanitised
        for email in ["alice@example.com", "bob@test.org"]
    )

print("\nEight-response evaluation: PASS")
