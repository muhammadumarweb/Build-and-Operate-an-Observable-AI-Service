"""Deterministic synthetic training data for the support-ticket intent classifier.

The same seed always produces byte-identical data/train.csv, so the data
version (its SHA-256) is reproducible on any machine.

    python -m pipeline.generate_data
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from app.settings import DATA_DIR

DATA_VERSION = "synthetic-v1.0"
SEED = 42
PER_CLASS = 140

FILLERS = {
    "plan": ["premium", "basic", "family", "annual", "monthly", "pro", "student"],
    "amount": ["$9.99", "$49", "$120", "15 dollars", "Rs 2500", "20 euros"],
    "card": ["credit card", "debit card", "bank account", "PayPal account", "visa card"],
    "month": ["January", "March", "last month", "this month", "October"],
    "feature": ["the dashboard", "settings", "the camera", "search", "the chat", "reports", "the editor"],
    "code": ["500", "404", "E102", "0x80070005", "503", "403"],
    "action": ["upload a file", "save my work", "export a report", "open the app", "log a new entry"],
    "platform": ["android", "iOS", "windows", "mac", "web"],
    "device": ["phone", "tablet", "iPhone", "Android phone", "laptop", "PC"],
    "login": ["Google", "Facebook", "Apple", "work"],
    "order": ["#12345", "88213", "A-5521", "#99031", "40017"],
    "city": ["Lahore", "Faisalabad", "Karachi", "Dubai", "London", "Multan"],
    "days": ["5", "10", "two weeks", "three", "seven"],
}

TEMPLATES = {
    "billing": [
        "I was charged twice for my {plan} subscription",
        "why is there an extra charge of {amount} on my {card}",
        "my invoice for {month} is wrong",
        "please send me a receipt for my last payment",
        "how do I update my payment method",
        "I want a refund for the {amount} charge",
        "the price on my bill went up without notice",
        "my {card} payment was declined but money was deducted",
        "can I get a copy of my invoice for {month}",
        "I was billed after my free trial ended",
        "there is a charge I do not recognise on my statement",
        "you took {amount} from my {card} by mistake",
        "how can I pay with a different {card}",
        "the amount on my bill does not match the {plan} plan price",
    ],
    "technical": [
        "the app keeps crashing when I open {feature}",
        "I get error code {code} when I try to {action}",
        "the {platform} app is very slow and freezes",
        "{feature} is not loading on my {device}",
        "the screen goes blank after the latest update",
        "notifications stopped working on my {device}",
        "the website shows a {code} error",
        "sync is broken between my {device} and my laptop",
        "videos won't play, it just keeps buffering",
        "the upload button does nothing when I click it",
        "the page never finishes loading when I {action}",
        "{feature} shows an error and closes on {platform}",
        "after the update the app freezes on my {device}",
        "I cannot {action}, the app hangs",
    ],
    "account": [
        "I forgot my password and can't log in",
        "how do I reset my password",
        "my account is locked after too many login attempts",
        "I am not receiving the two factor authentication code",
        "my 2FA code is not working",
        "I want to change the email address on my account",
        "someone else may have logged into my account",
        "how can I update my username and profile",
        "the verification email never arrived",
        "I can't sign in with my {login} account",
        "please help me recover my account",
        "the password reset link has expired",
        "I think my account was hacked",
        "how do I change the phone number linked to my login",
    ],
    "shipping": [
        "where is my order {order}",
        "my package has not arrived yet",
        "the tracking number for my order is not working",
        "my parcel was delivered to the wrong address",
        "how long does delivery take to {city}",
        "the courier marked my order delivered but I didn't get it",
        "can I change the delivery address for order {order}",
        "my shipment is stuck in transit for {days} days",
        "do you ship to {city}",
        "the box arrived damaged",
        "when will my order {order} be delivered",
        "my package was lost by the courier",
        "the tracking page says delivered but there is no parcel",
        "it has been {days} days and my order {order} is not here",
    ],
    "cancellation": [
        "I want to cancel my {plan} subscription",
        "please cancel my membership",
        "how do I stop auto renewal",
        "I don't want the service anymore, please cancel",
        "unsubscribe me from the {plan} plan",
        "I would like to terminate my contract",
        "stop my subscription at the end of this month",
        "cancel my {plan} plan immediately",
        "how do I turn off my recurring subscription",
        "I want to end my membership",
        "please do not renew my {plan} subscription",
        "I no longer need the {plan} plan, cancel it",
        "how can I cancel the subscription before it renews",
        "terminate my {plan} membership today",
    ],
}

PREFIXES = ["", "", "", "hi, ", "hello team, ", "urgent: ", "please help, ", "good morning, "]
SUFFIXES = ["", "", "", " please", " asap", " thanks", " what should I do?", " this is frustrating"]


def _add_typo(text: str, rng: random.Random) -> str:
    """Swap two neighbouring letters in one word to mimic real typos."""
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def generate(seed: int = SEED, per_class: int = PER_CLASS) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for label in sorted(TEMPLATES):
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_class and attempts < per_class * 50:
            attempts += 1
            template = rng.choice(TEMPLATES[label])
            text = template.format(**{k: rng.choice(v) for k, v in FILLERS.items()})
            text = rng.choice(PREFIXES) + text + rng.choice(SUFFIXES)
            if rng.random() < 0.10:
                text = _add_typo(text, rng)
            if rng.random() < 0.5:
                text = text[0].upper() + text[1:]
            if text not in seen:
                seen.add(text)
                rows.append((text, label))
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["text", "label"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "train.csv")
    args = parser.parse_args()
    rows = generate()
    write_csv(rows, args.out)
    print(f"wrote {len(rows)} rows ({DATA_VERSION}) -> {args.out}")


if __name__ == "__main__":
    main()
