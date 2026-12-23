"""Deterministic reimbursement rules. No AI calls happen here."""
from datetime import date
from decimal import Decimal

APPROVED, REJECTED, MANUAL_REVIEW = "APPROVED", "REJECTED", "MANUAL_REVIEW"


def to_eur(analysis, rates: dict) -> Decimal | None:
    """Convert the document total, only using EUR or a configured rate."""
    if analysis.document_total is None or not analysis.currency:
        return None
    rate = Decimal(1) if analysis.currency == "EUR" else rates.get(analysis.currency)
    return None if rate is None else (analysis.document_total * rate).quantize(Decimal("0.01"))


def _valid_date(value: str | None) -> bool:
    try:
        date.fromisoformat(value or "")
        return True
    except ValueError:
        return False


def evaluate(analysis, claimed: Decimal | None, config, duplicate_of=()) -> tuple[str, str]:
    """Collect every finding, then apply one priority order.

    blockers: the evidence cannot be trusted, so MANUAL_REVIEW beats rejection.
    rejections: established policy violations.
    reviews: information a person still has to verify.
    """
    a = analysis
    blockers, rejections, reviews = [], [], []
    amount = to_eur(a, config.exchange_rates)

    if duplicate_of:
        blockers.append(f"the same document is also used by claim(s) {', '.join(duplicate_of)}")
    negative = (claimed is not None and claimed < 0) or (
        a.document_total is not None and a.document_total < 0)
    if negative or a.is_credit_note:
        blockers.append("this is a credit note or negative amount, so check the original invoice")
    if a.confidence == "low":
        blockers.append("AI confidence is low, so check all details against the document")

    if claimed is None:
        reviews.append("the claimed amount is missing or invalid")
    elif claimed == 0:
        reviews.append("the claimed amount is zero")
    if a.document_total is None:
        reviews.append("the document total could not be determined")
    elif not a.currency:
        reviews.append("the currency is not identified")
    elif amount is None:
        reviews.append(f"there is no trusted {a.currency} to EUR rate, so convert the amount")
    mismatch = (claimed is not None and amount is not None
                and abs(claimed - amount) > config.tolerance)
    if mismatch:
        reviews.append(f"claimed {claimed:.2f} EUR differs from document {amount:.2f} EUR")
    if not a.merchant:
        reviews.append("the merchant is missing")
    if not _valid_date(a.invoice_date):
        reviews.append("the document date is missing or unclear")
    if a.has_conflicts:
        reviews.append("the evidence is ambiguous or conflicting, so compare claim and document")

    if a.contains_alcohol:
        rejections.append("alcohol is not reimbursed")
    if a.is_personal_expense:
        rejections.append("personal expenses are not reimbursed")

    # A limit is only clearly exceeded if the document and any claimed amount both exceed it.
    basis = None
    if amount is not None:
        basis = amount if claimed is None else min(amount, claimed)

    purpose_required = True
    if a.category == "meal":
        limit = config.client_meal_limit if a.is_client_meal else config.meal_limit
        if basis is not None and basis > limit:
            kind = "client meal" if a.is_client_meal else "meal"
            rejections.append(f"{basis:.2f} EUR exceeds the {limit} EUR {kind} limit")
        if a.is_client_meal and not a.client_name:
            reviews.append("the client name is not stated")
    elif a.category == "transport":
        if a.transport_type == "public" and a.is_public_transport:
            purpose_required = False
        elif a.transport_type == "taxi" and not a.is_public_transport:
            if not a.business_purpose or a.is_business_taxi is not True:
                rejections.append("the taxi ride has no established business purpose")
        else:
            reviews.append("the type of transport is unclear")
    elif a.category == "accommodation":
        if not a.accommodation_nights:
            reviews.append("the number of nights is missing")
        elif basis is not None:
            nightly = basis / a.accommodation_nights
            if nightly > config.night_limit:
                rejections.append(f"{nightly:.2f} EUR per night exceeds the "
                                  f"{config.night_limit} EUR limit")
    elif a.category in ("equipment", "software", "services"):
        # Either amount being above the threshold requires a person.
        if any(v is not None and v > config.auto_limit for v in (amount, claimed)):
            reviews.append(f"the amount is above {config.auto_limit} EUR and needs approval")
    else:
        reviews.append("no policy rule covers the category 'other'")

    if purpose_required and not a.business_purpose:
        reviews.append("the business purpose is missing or unclear")

    if blockers:
        return MANUAL_REVIEW, _sentence("Verify", blockers + rejections + reviews)
    if rejections:
        return REJECTED, _sentence("Rejected", rejections)
    if reviews:
        return MANUAL_REVIEW, _sentence("Verify", reviews)
    return APPROVED, f"The {a.category} expense satisfies all applicable policy rules."


def _sentence(prefix: str, findings: list[str]) -> str:
    return f"{prefix}: {'; '.join(findings)}."
