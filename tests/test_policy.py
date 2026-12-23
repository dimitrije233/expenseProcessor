import json
import sys
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from ai_processor import AIError, GeminiProcessor, RateLimiter  # noqa: E402
from config import Config  # noqa: E402
from duplicate_checker import find_duplicates  # noqa: E402
from policy_engine import evaluate  # noqa: E402

CONFIG = Config()


def payload(**changes):
    data = dict(category="meal", line_items=[], document_total=20, currency="EUR",
                merchant="Cafe", invoice_date="2026-01-05", invoice_number="1",
                description="Lunch", business_purpose="Work travel", client_name=None,
                accommodation_nights=None, transport_type=None, is_business_taxi=None,
                is_personal_expense=False, contains_alcohol=False, is_public_transport=False,
                is_client_meal=False, is_credit_note=False, has_conflicts=False,
                confidence="high", notes=None)
    return data | changes


def analysis(**changes):
    from ai_processor import parse_response
    return parse_response(json.dumps(payload(**changes)))


TAXI = dict(category="transport", transport_type="taxi")
HOTEL = dict(category="accommodation", accommodation_nights=2)
CLIENT = dict(is_client_meal=True, client_name="Acme")


@pytest.mark.parametrize("changes,amount,expected", [
    ({}, 30, "APPROVED"),
    ({}, 30.01, "REJECTED"),
    (CLIENT, 80, "APPROVED"),
    (CLIENT, 81, "REJECTED"),
    ({"is_client_meal": True}, 50, "MANUAL_REVIEW"),
    ({"category": "transport", "transport_type": "public", "is_public_transport": True,
      "business_purpose": None}, 500, "APPROVED"),
    (TAXI | {"is_business_taxi": True}, 40, "APPROVED"),
    (TAXI | {"is_business_taxi": False}, 40, "REJECTED"),
    (TAXI | {"business_purpose": None}, 40, "REJECTED"),
    ({"category": "transport", "transport_type": "unknown"}, 40, "MANUAL_REVIEW"),
    (HOTEL, 240, "APPROVED"),
    (HOTEL, 241, "REJECTED"),
    (HOTEL | {"accommodation_nights": None}, 100, "MANUAL_REVIEW"),
    ({"category": "equipment"}, 200, "APPROVED"),
    ({"category": "equipment"}, 200.01, "MANUAL_REVIEW"),
    ({"contains_alcohol": True}, 20, "REJECTED"),
    ({"is_personal_expense": True}, 20, "REJECTED"),
    ({"business_purpose": None}, 20, "MANUAL_REVIEW"),
    ({"confidence": "low", "contains_alcohol": True}, 20, "MANUAL_REVIEW"),
    ({"currency": "USD"}, 20, "MANUAL_REVIEW"),
    ({"category": "other"}, 20, "MANUAL_REVIEW"),
])
def test_rules(changes, amount, expected):
    total = D(str(amount))
    assert evaluate(analysis(document_total=amount, **changes), total, CONFIG)[0] == expected


def test_amount_mismatch_and_tolerance():
    assert evaluate(analysis(), D("25"), CONFIG)[0] == "MANUAL_REVIEW"
    assert evaluate(analysis(), D("20.01"), CONFIG)[0] == "APPROVED"


def test_negative_amount_beats_rejection():
    result = evaluate(analysis(document_total=-20, contains_alcohol=True), D("-20"), CONFIG)
    assert result[0] == "MANUAL_REVIEW"


def test_duplicates():
    assert find_duplicates([[("bytes", "a")], [("bytes", "a")], [("bytes", "b")]]) == {
        0: [1], 1: [0]}
    assert evaluate(analysis(), D("20"), CONFIG, ["2"])[0] == "MANUAL_REVIEW"


def test_largest_line_item_category():
    items = [{"description": "a", "amount": 5, "category": "meal"},
             {"description": "b", "amount": 15, "category": "equipment"}]
    assert analysis(line_items=items).category == "equipment"


def fake_processor(*outcomes, retries=2):
    """A processor whose mocked Gemini returns or raises the outcomes in order."""
    queue = list(outcomes)

    def generate_content(**_):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return GeminiProcessor(replace(CONFIG, max_retries=retries), client, sleep=lambda _: None,
                           limiter=SimpleNamespace(wait=lambda: None))


GOOD = json.dumps(payload())
TEXT = "Cafe 2026-01-05 Lunch Total 20.00 EUR"


def test_retries_then_succeeds():
    busy = errors.APIError(429, {"error": {"message": "busy"}})
    processor = fake_processor(busy, TimeoutError(), GOOD)
    assert processor.analyse(TEXT, {}).document_total == 20


def test_gives_up_on_bad_output_and_exhausted_retries():
    with pytest.raises(AIError):
        fake_processor("not json", "[]").analyse(TEXT, {})
    with pytest.raises(AIError):
        fake_processor(TimeoutError(), retries=0).analyse(TEXT, {})


def test_invented_client_and_total_are_caught():
    reply = json.dumps(payload(client_name="Ghost Ltd", document_total=99))
    result = fake_processor(reply).analyse(TEXT, {})
    assert result.client_name is None and result.has_conflicts


def test_rate_limiter_spacing():
    now, waits = [100.0], []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(10, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
    assert waits == [6.0, 6.0]
