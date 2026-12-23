"""Command-line entry point."""
import argparse
import csv
import json
import logging
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd

from ai_processor import AIError, GeminiProcessor
from config import ROOT, Config
from duplicate_checker import document_keys, find_duplicates
from pdf_extractor import DocumentError, load_document
from policy_engine import MANUAL_REVIEW, evaluate, to_eur

log = logging.getLogger("expenses")
OUTPUT_COLUMNS = ["id", "category", "amount_eur", "decision", "reasoning"]
ID_COLUMNS = ("id", "claim_id")
FILE_COLUMNS = ("document", "document_path", "filename", "file_name", "file", "pdf",
                "pdf_file", "attachment", "receipt", "invoice", "document_file")


def pick_column(columns, candidates, requested=None) -> str:
    if requested:
        if requested.lower() in columns:
            return requested.lower()
        raise ValueError(f"column '{requested}' not found; available: {', '.join(columns)}")
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"no column among {candidates}; available: {', '.join(columns)}")


def read_claims(path: Path, file_column=None):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                        encoding="utf-8-sig", sep=None, engine="python", index_col=False)
    frame.columns = [c.strip().lower() for c in frame.columns]
    columns = list(frame.columns)
    id_col = pick_column(columns, ID_COLUMNS)
    file_col = pick_column(columns, FILE_COLUMNS, file_column)
    pick_column(columns, ("amount_eur",))
    claims = frame.fillna("").to_dict("records")
    return claims, id_col, file_col


def parse_amount(value: str) -> Decimal | None:
    value = value.strip()
    if not re.fullmatch(r"-?\d+([.,]\d{1,2})?", value):
        return None
    return Decimal(value.replace(",", "."))


def process(claims, id_col, file_col, documents_dir, processor, config) -> list[dict]:
    """Analyse every claim first, then detect duplicates and apply the policy."""
    states = []
    for number, claim in enumerate(claims, 1):
        claim_id = claim[id_col]
        state = {"id": claim_id, "claimed": parse_amount(claim["amount_eur"]),
                 "analysis": None, "keys": [], "error": ""}
        states.append(state)
        log.info("Processing claim %s (%d/%d)", claim_id or "<no id>", number, len(claims))
        try:
            document = load_document(documents_dir, claim[file_col])
            state["keys"] = document_keys(document)
            if document.error:
                raise DocumentError(document.error)
            state["analysis"] = processor.analyse(document.text, claim)
            state["keys"] = document_keys(document, state["analysis"])
        except (DocumentError, AIError) as exc:
            state["error"] = str(exc)
        except Exception as exc:  # one bad claim must not stop the run
            log.error("Claim %s failed: %s", claim_id, type(exc).__name__)
            state["error"] = "Unexpected processing error; review this claim manually."

    duplicates = find_duplicates([s["keys"] for s in states])
    ids = [s["id"] for s in states]
    rows = []
    for index, state in enumerate(states):
        others = [ids[i] or f"row {i + 1}" for i in duplicates.get(index, [])]
        analysis, claimed = state["analysis"], state["claimed"]
        if analysis:
            decision, reasoning = evaluate(analysis, claimed, config, others)
        else:
            decision = MANUAL_REVIEW
            reasoning = f"Verify this claim manually. {state['error'].rstrip('.')}."
            if others:
                reasoning = (f"Verify duplicate use with claim(s) {', '.join(others)}. "
                             f"{state['error'].rstrip('.')}.")
        if not state["id"] or ids.count(state["id"]) > 1:
            decision = MANUAL_REVIEW
            reasoning = "Verify the claim ID, which is missing or repeated in claims.csv."
        amount = claimed
        if amount is None and analysis:
            amount = to_eur(analysis, config.exchange_rates)
        rows.append({"id": state["id"],
                     "category": analysis.category if analysis else "other",
                     "amount_eur": "" if amount is None else f"{amount:.2f}",
                     "decision": decision, "reasoning": reasoning})
    return rows


def write_results(rows: list[dict], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Process employee expense claims.")
    parser.add_argument("--claims", type=Path, default=ROOT / "claims.csv")
    parser.add_argument("--documents", type=Path, default=ROOT / "documents")
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--file-column", help="claims.csv column naming the PDF")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        config = Config.from_env()
        if not config.api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        if not args.documents.is_dir():
            raise ValueError(f"documents folder not found: {args.documents}")
        claims, id_col, file_col = read_claims(args.claims, args.file_column)
    except (OSError, ValueError, json.JSONDecodeError, ArithmeticError,
            csv.Error, pd.errors.ParserError) as exc:
        log.error("Cannot start: %s", exc)
        return 2

    rows = process(claims, id_col, file_col, args.documents, GeminiProcessor(config), config)
    write_results(rows, args.output)
    log.info("Wrote %d rows for %d claims to %s", len(rows), len(claims), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
