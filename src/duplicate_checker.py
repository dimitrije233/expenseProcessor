"""Finds claims that submit the same document."""
import hashlib
from collections import defaultdict


def document_keys(document, analysis=None) -> list[tuple]:
    """Identities of a document: path, bytes, text content and invoice details."""
    keys = [("path", str(document.path)), ("bytes", document.file_hash)]
    if document.text:
        normalised = " ".join(document.text.casefold().split())
        keys.append(("text", hashlib.sha256(normalised.encode()).hexdigest()))
    if analysis and analysis.merchant and analysis.document_total is not None:
        merchant = " ".join(analysis.merchant.casefold().split())
        if analysis.invoice_number:
            keys.append(("number", merchant, analysis.invoice_number.casefold()))
        elif analysis.invoice_date:
            keys.append(("details", merchant, analysis.invoice_date,
                         analysis.document_total, analysis.currency))
    return keys


def find_duplicates(keys_per_claim: list[list[tuple]]) -> dict[int, list[int]]:
    """Map each affected claim index to the other indexes sharing any key."""
    groups = defaultdict(set)
    for index, keys in enumerate(keys_per_claim):
        for key in keys:
            groups[key].add(index)
    result = defaultdict(set)
    for members in groups.values():
        for index in members:
            result[index] |= members - {index}
    return {i: sorted(others) for i, others in result.items() if others}
