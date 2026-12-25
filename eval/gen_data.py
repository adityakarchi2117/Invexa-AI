"""
Deterministic labelled SYNTHETIC invoice dataset generator for Invexa-AI evaluation.

Produces structured invoice records matching the real pipeline input shape
(FraudScorer.score_invoice / EmbeddingEngine.build_invoice_text / ExpenseClassifier)
plus rendered plain-text invoice content (`raw_text`) for OCR/extraction/RAG tests.

All generated records are SYNTHETIC and explicitly marked with `is_synthetic=True`.
No real customer, vendor, or tax data is used.

Usage:
    python -m eval.gen_data
    python -m eval.gen_data --seed 42 --output-dir eval/data
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "data"

# ============================================
# GSTIN Checksum Helper (mirrors GST spec)
# ============================================

_CHAR_VALUES: Dict[str, int] = {str(i): i for i in range(10)}
_CHAR_VALUES.update({chr(65 + i): 10 + i for i in range(26)})


def compute_gstin_check_digit(first14: str) -> str:
    """Compute the mod-36 check digit for the first 14 chars of an Indian GSTIN."""
    total = 0
    for idx, ch in enumerate(first14):
        val = _CHAR_VALUES[ch]
        factor = 2 if (idx + 1) % 2 == 0 else 1
        product = val * factor
        total += (product // 36) + (product % 36)
    remainder = total % 36
    check_val = (36 - remainder) % 36
    return str(check_val) if check_val < 10 else chr(55 + check_val)


def make_valid_gstin(state_code: str, pan: str, entity: str = "1") -> str:
    """Build a structurally valid 15-character synthetic GSTIN with valid check digit."""
    first14 = f"{state_code}{pan}{entity}Z".upper()
    return first14 + compute_gstin_check_digit(first14)


# ============================================
# Synthetic Vendor Catalog (10 categories)
# ============================================

CLEAN_VENDORS: List[Dict[str, Any]] = [
    {
        "name": "TechVista Cloud Pvt Ltd",
        "gst": make_valid_gstin("27", "AADCT1234F", "1"),
        "category": "Software & Subscriptions",
        "amount_range": (18000.0, 55000.0),
        "gst_rate": 18,
        "items": [
            "Cloud infrastructure hosting",
            "Managed PostgreSQL database cluster",
            "API gateway compute hours",
            "Kubernetes cluster subscription",
            "Object storage archival tier",
        ],
    },
    {
        "name": "Bharat Office Mart LLP",
        "gst": make_valid_gstin("29", "AADCB5678G", "1"),
        "category": "Office Supplies",
        "amount_range": (3500.0, 14500.0),
        "gst_rate": 12,
        "items": [
            "A4 copier paper reams",
            "Laser printer toner cartridges",
            "Ergonomic mesh desk chairs",
            "Whiteboard markers and stationery kit",
            "Laminating pouches and binders",
        ],
    },
    {
        "name": "Velocity Business Travels",
        "gst": make_valid_gstin("09", "AADCV2345K", "1"),
        "category": "Travel",
        "amount_range": (8500.0, 32000.0),
        "gst_rate": 5,
        "items": [
            "Domestic flight booking Bengaluru to Mumbai",
            "Business hotel accommodation 3 nights",
            "Airport cab transfers round trip",
            "Train ticket reservation Delhi to Jaipur",
            "Conference travel shuttle pass",
        ],
    },
    {
        "name": "SpiceRoute Corporate Catering",
        "gst": make_valid_gstin("33", "AADCS7890J", "1"),
        "category": "Food & Dining",
        "amount_range": (4200.0, 18500.0),
        "gst_rate": 5,
        "items": [
            "Executive board meeting lunch buffet",
            "Monthly pantry coffee beans and tea",
            "Team hackathon dinner catering",
            "Client workshop refreshment platters",
            "Quarterly townhall snack boxes",
        ],
    },
    {
        "name": "GreenGrid Power Utilities",
        "gst": make_valid_gstin("07", "AAECG3456I", "1"),
        "category": "Utilities",
        "amount_range": (12000.0, 38000.0),
        "gst_rate": 18,
        "items": [
            "Commercial electricity supply bill",
            "Backup diesel generator fuel charge",
            "Water supply and sewage charges",
            "HVAC chilled water metering",
            "Rooftop solar net-metering fee",
        ],
    },
    {
        "name": "Pinnacle Digital Marketing",
        "gst": make_valid_gstin("27", "AADCP6789L", "1"),
        "category": "Marketing",
        "amount_range": (15000.0, 48000.0),
        "gst_rate": 18,
        "items": [
            "Paid search advertising campaign",
            "LinkedIn B2B lead generation ads",
            "Trade show booth branding banners",
            "Product launch video production",
            "SEO technical audit and content plan",
        ],
    },
    {
        "name": "Summit Legal Advisors LLP",
        "gst": make_valid_gstin("29", "AADCS9012M", "1"),
        "category": "Professional Services",
        "amount_range": (22000.0, 62000.0),
        "gst_rate": 18,
        "items": [
            "Annual statutory compliance audit",
            "Vendor NDA contract drafting",
            "Trademark filing advisory retainer",
            "Employment policy legal review",
            "Taxation reconciliation consulting",
        ],
    },
    {
        "name": "Evergreen Facility Care",
        "gst": make_valid_gstin("24", "AADCE1234N", "1"),
        "category": "Maintenance",
        "amount_range": (6500.0, 21000.0),
        "gst_rate": 18,
        "items": [
            "Office housekeeping monthly AMC",
            "Fire extinguisher inspection and refill",
            "Elevator preventive maintenance",
            "Air conditioner filter servicing",
            "Electrical panel thermal audit",
        ],
    },
    {
        "name": "DataStream Fiber Telecom",
        "gst": make_valid_gstin("07", "AADCD5678P", "1"),
        "category": "Telecommunications",
        "amount_range": (7000.0, 24000.0),
        "gst_rate": 18,
        "items": [
            "Dedicated 1Gbps fiber broadband lease line",
            "Corporate SIP trunk voice channels",
            "Team mobile postpaid data pool",
            "SD-WAN branch VPN connectivity",
            "Toll-free support hotline rental",
        ],
    },
    {
        "name": "NexGen SaaS Tools Inc",
        "gst": make_valid_gstin("06", "AADCN3456Q", "1"),
        "category": "Software & Subscriptions",
        "amount_range": (11000.0, 39000.0),
        "gst_rate": 18,
        "items": [
            "CI/CD build runner enterprise seats",
            "Error monitoring telemetry plan",
            "Project tracking workspace renewal",
            "SSO identity provider annual license",
            "Design collaboration tool team plan",
        ],
    },
    {
        "name": "UrbanCourier Logistics Ltd",
        "gst": make_valid_gstin("24", "AADCU1234R", "1"),
        "category": "Miscellaneous",
        "amount_range": (2800.0, 12500.0),
        "gst_rate": 18,
        "items": [
            "Intercity document courier dispatch",
            "Warehouse pallet storage fee",
            "Packaging tape and corrugated boxes",
            "Hardware return shipment insurance",
            "Express overnight parcel delivery",
        ],
    },
    {
        "name": "SecureAudit Cyber Services",
        "gst": make_valid_gstin("33", "AADCS2345S", "1"),
        "category": "Professional Services",
        "amount_range": (20000.0, 58000.0),
        "gst_rate": 18,
        "items": [
            "Web application penetration testing",
            "SOC 2 readiness gap assessment",
            "Endpoint security policy hardening",
            "Cloud IAM permissions review",
            "Incident response tabletop exercise",
        ],
    },
]

SUSPICIOUS_NEW_VENDORS: List[Dict[str, str]] = [
    {"name": "Apex Shell Trading Co", "gst": make_valid_gstin("27", "AAECA9988K", "1"), "category": "Miscellaneous"},
    {"name": "QuickSettle Holdings", "gst": make_valid_gstin("07", "AAECQ7766L", "1"), "category": "Miscellaneous"},
    {"name": "Phantom Supply Network", "gst": make_valid_gstin("29", "AAECP5544M", "1"), "category": "Professional Services"},
    {"name": "OmniBridge Ventures", "gst": make_valid_gstin("09", "AAECO3322N", "1"), "category": "Consulting"},
    {"name": "SilverLine Facade Corp", "gst": make_valid_gstin("24", "AAECS1100P", "1"), "category": "Marketing"},
    {"name": "ZeroTrace Logistics", "gst": make_valid_gstin("33", "AAECZ8811Q", "1"), "category": "Miscellaneous"},
    {"name": "RapidFund Advisory", "gst": make_valid_gstin("06", "AAECR6622R", "1"), "category": "Professional Services"},
    {"name": "Vortex Global Exports", "gst": make_valid_gstin("27", "AAECV4433S", "1"), "category": "Office Supplies"},
]


def _make_non_round_subtotal(rng: random.Random, lo: float, hi: float) -> float:
    """Sample a realistic non-round subtotal so clean invoices don't trip round-amount heuristics."""
    val = round(rng.uniform(lo, hi), 2)
    # Avoid exact multiples of 1000 on clean invoices
    if abs(val % 1000) < 1.0:
        val = round(val + rng.uniform(17.35, 341.80), 2)
    return val


def _build_line_items(
    rng: random.Random,
    vendor_items: List[str],
    subtotal: float,
    gst_rate: int,
    break_line_items: bool = False,
) -> List[Dict[str, Any]]:
    """Create 1-3 line items summing cleanly (or intentionally not) to `subtotal`."""
    n_items = rng.randint(1, 3)
    chosen = rng.sample(vendor_items, k=min(n_items, len(vendor_items)))
    weights = [rng.uniform(0.6, 1.4) for _ in chosen]
    w_sum = sum(weights)

    items: List[Dict[str, Any]] = []
    running = 0.0
    for idx, desc in enumerate(chosen):
        qty = rng.randint(1, 5)
        if idx < len(chosen) - 1:
            amount = round(subtotal * (weights[idx] / w_sum), 2)
            running += amount
        else:
            amount = round(subtotal - running, 2)
        if break_line_items and idx == 0:
            # Tamper line item amount without changing declared subtotal
            amount = round(amount * rng.uniform(0.45, 0.70), 2)
        unit_price = round(amount / qty, 2)
        items.append({
            "description": desc,
            "quantity": qty,
            "unit_price": unit_price,
            "amount": amount,
            "tax_rate": float(gst_rate),
        })
    return items


def _compute_amounts(
    rng: random.Random,
    subtotal: float,
    gst_rate: int,
) -> Dict[str, float]:
    """Compute clean GST breakdown (either CGST+SGST or IGST)."""
    tax_amount = round(subtotal * gst_rate / 100.0, 2)
    if rng.random() < 0.7:
        cgst = round(tax_amount / 2.0, 2)
        sgst = round(tax_amount - cgst, 2)
        igst = 0.0
    else:
        cgst = 0.0
        sgst = 0.0
        igst = tax_amount
    total_amount = round(subtotal + tax_amount, 2)
    return {
        "subtotal": round(subtotal, 2),
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
    }


def _corrupt_gstin(rng: random.Random, valid_gst: str, mode: str) -> str:
    """Produce a labelled invalid GSTIN covering multiple failure modes."""
    if mode == "bad_checksum":
        last = valid_gst[-1]
        replacement = "0" if last != "0" else "1"
        return valid_gst[:-1] + replacement
    if mode == "invalid_state":
        bad_state = rng.choice(["00", "99", "88", "45"])
        return bad_state + valid_gst[2:]
    if mode == "bad_pos14":
        return valid_gst[:13] + rng.choice(["A", "X", "9"]) + valid_gst[14]
    if mode == "wrong_length":
        return valid_gst[:12]
    # malformed pattern
    return "27ABC1234INVALID"


def _apply_amount_tamper(
    rng: random.Random,
    amounts: Dict[str, float],
    vendor_items: List[str],
    gst_rate: int,
    tamper_mode: str,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], str]:
    """Apply a specific amount inconsistency and return (amounts, line_items, subtype)."""
    a = dict(amounts)
    break_items = False

    if tamper_mode == "inflated_total":
        a["total_amount"] = round(a["total_amount"] * rng.uniform(1.15, 1.45), 2)
    elif tamper_mode == "tax_mismatch":
        # Change tax_amount while keeping cgst/sgst/igst and subtotal unchanged
        a["tax_amount"] = round(a["tax_amount"] * rng.uniform(1.4, 1.9), 2)
    elif tamper_mode == "cgst_sgst_skew":
        if a["cgst"] == 0.0 and a["sgst"] == 0.0:
            half = round(a["tax_amount"] / 2.0, 2)
            a["cgst"] = half
            a["sgst"] = half
            a["igst"] = 0.0
        a["cgst"] = round(a["cgst"] * rng.uniform(1.6, 2.2), 2)
        a["tax_amount"] = round(a["cgst"] + a["sgst"], 2)
        a["total_amount"] = round(a["subtotal"] + a["tax_amount"], 2)
    elif tamper_mode == "excessive_tax_rate":
        a["tax_amount"] = round(a["subtotal"] * rng.uniform(0.35, 0.55), 2)
        a["igst"] = a["tax_amount"]
        a["cgst"] = 0.0
        a["sgst"] = 0.0
        a["total_amount"] = round(a["subtotal"] + a["tax_amount"], 2)
    elif tamper_mode == "negative_amount":
        a["tax_amount"] = -abs(a["tax_amount"])
        a["total_amount"] = round(a["subtotal"] + a["tax_amount"], 2)
    elif tamper_mode == "line_items_mismatch":
        break_items = True
    else:
        raise ValueError(f"Unknown tamper_mode: {tamper_mode}")

    line_items = _build_line_items(rng, vendor_items, a["subtotal"], gst_rate, break_line_items=break_items)
    return a, line_items, tamper_mode


def render_invoice_text(record: Dict[str, Any]) -> str:
    """Render a structured invoice record into realistic OCR-style invoice text."""
    lines = [
        "TAX INVOICE",
        f"Vendor: {record['vendor_name']}",
        f"GSTIN: {record['gst_number']}",
        f"Invoice No: {record['invoice_number']}",
        f"Invoice Date: {record['invoice_date']}",
        f"Due Date: {record['due_date']}",
        f"Category: {record['expense_category']}",
        "Line Items:",
    ]
    for item in record.get("line_items", []):
        lines.append(
            f"- {item['description']} | Qty: {item['quantity']} | "
            f"Rate: {item['unit_price']:.2f} | Amount: {item['amount']:.2f}"
        )
    lines.append(f"Subtotal: {record['subtotal']:.2f}")
    if record.get("cgst", 0):
        lines.append(f"CGST: {record['cgst']:.2f}")
    if record.get("sgst", 0):
        lines.append(f"SGST: {record['sgst']:.2f}")
    if record.get("igst", 0):
        lines.append(f"IGST: {record['igst']:.2f}")
    lines.append(f"Tax Amount: {record['tax_amount']:.2f}")
    lines.append(f"Grand Total: {record['total_amount']:.2f}")
    if record.get("notes"):
        lines.append(f"Notes: {record['notes']}")
    return "\n".join(lines)


def _make_record(
    inv_id: int,
    invoice_number: str,
    vendor_name: str,
    gst_number: str,
    invoice_date: str,
    due_date: str,
    amounts: Dict[str, float],
    expense_category: str,
    line_items: List[Dict[str, Any]],
    fraud_types: List[str],
    subtype: str,
    notes: str = "",
    duplicate_of_id: Optional[int] = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "id": inv_id,
        "invoice_number": invoice_number,
        "vendor_name": vendor_name,
        "gst_number": gst_number,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "subtotal": amounts["subtotal"],
        "tax_amount": amounts["tax_amount"],
        "cgst": amounts["cgst"],
        "sgst": amounts["sgst"],
        "igst": amounts["igst"],
        "total_amount": amounts["total_amount"],
        "currency": "INR",
        "expense_category": expense_category,
        "line_items": line_items,
        "notes": notes,
        "file_name": f"synthetic_inv_{inv_id:04d}.txt",
        "source_type": "synthetic",
        "is_synthetic": True,
        "is_fraud": bool(fraud_types),
        "fraud_types": list(fraud_types),
        "fraud_subtype": subtype,
        "duplicate_of_id": duplicate_of_id,
    }
    record["raw_text"] = render_invoice_text(record)
    return record


def generate_dataset(seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """
    Generate a deterministic labelled synthetic invoice dataset (264 invoices):
      - 160 clean invoices (12 established vendors)
      -  20 duplicates (10 exact, 10 near)
      -  20 invalid_gst (4 per failure mode across 5 modes)
      -  20 amount_mismatch (across 6 tamper modes, incl. line-item mismatch)
      -  20 vendor_anomaly (10 unseen high-value vendors + 10 spike on existing vendor)
      -  24 combined multi-signal fraud (6 each of 4 combinations)

    Returns a list of dicts matching the Invexa-AI pipeline input shape.
    """
    rng = random.Random(seed)
    base_date = date(2024, 4, 1)
    records: List[Dict[str, Any]] = []
    inv_id = 1
    seq = 1001

    def next_inv_no(prefix: str = "INV") -> str:
        nonlocal seq
        year = 2024 if seq < 1150 else 2025
        code = f"{prefix}-{year}-{seq:04d}"
        seq += 1
        return code

    def rand_dates(day_offset_lo: int = 0, day_offset_hi: int = 360) -> Tuple[str, str]:
        d = base_date + timedelta(days=rng.randint(day_offset_lo, day_offset_hi))
        due = d + timedelta(days=rng.choice([15, 30, 45]))
        return d.isoformat(), due.isoformat()

    # 1. Clean invoices (160) — ensure every vendor appears many times
    clean_records: List[Dict[str, Any]] = []
    for i in range(160):
        vendor = CLEAN_VENDORS[i % len(CLEAN_VENDORS)]
        lo, hi = vendor["amount_range"]
        subtotal = _make_non_round_subtotal(rng, lo, hi)
        amounts = _compute_amounts(rng, subtotal, vendor["gst_rate"])
        line_items = _build_line_items(rng, vendor["items"], amounts["subtotal"], vendor["gst_rate"])
        inv_date, due_date = rand_dates(0, 330)
        note = f"Monthly billing ref #{rng.randint(100, 999)} — standard NET terms."
        rec = _make_record(
            inv_id=inv_id,
            invoice_number=next_inv_no("INV"),
            vendor_name=vendor["name"],
            gst_number=vendor["gst"],
            invoice_date=inv_date,
            due_date=due_date,
            amounts=amounts,
            expense_category=vendor["category"],
            line_items=line_items,
            fraud_types=[],
            subtype="clean",
            notes=note,
        )
        records.append(rec)
        clean_records.append(rec)
        inv_id += 1

    # 2. Duplicates (20): 10 exact + 10 near
    dup_sources = rng.sample(clean_records[:120], k=20)
    for idx, src in enumerate(dup_sources):
        amounts = {
            "subtotal": src["subtotal"],
            "tax_amount": src["tax_amount"],
            "cgst": src["cgst"],
            "sgst": src["sgst"],
            "igst": src["igst"],
            "total_amount": src["total_amount"],
        }
        if idx < 10:
            inv_no = src["invoice_number"]
            inv_date = src["invoice_date"]
            due_date = src["due_date"]
            subtype = "exact_duplicate"
        else:
            # Near duplicate: slightly altered invoice number or date, same vendor/amount/GST
            if idx % 2 == 0:
                inv_no = src["invoice_number"] + "R"
                inv_date = src["invoice_date"]
            else:
                inv_no = src["invoice_number"].replace("INV-", "INV0-")
                orig_d = date.fromisoformat(src["invoice_date"])
                inv_date = (orig_d + timedelta(days=rng.randint(1, 3))).isoformat()
            due_date = src["due_date"]
            subtype = "near_duplicate"
        rec = _make_record(
            inv_id=inv_id,
            invoice_number=inv_no,
            vendor_name=src["vendor_name"],
            gst_number=src["gst_number"],
            invoice_date=inv_date,
            due_date=due_date,
            amounts=amounts,
            expense_category=src["expense_category"],
            line_items=[dict(it) for it in src["line_items"]],
            fraud_types=["duplicate"],
            subtype=subtype,
            notes="Resubmitted invoice copy.",
            duplicate_of_id=src["id"],
        )
        records.append(rec)
        inv_id += 1

    # 3. Invalid GST (20): 4 of each of 5 corruption modes
    gst_modes = ["bad_checksum", "invalid_state", "bad_pos14", "wrong_length", "malformed"]
    for i in range(20):
        vendor = CLEAN_VENDORS[i % len(CLEAN_VENDORS)]
        mode = gst_modes[i % len(gst_modes)]
        lo, hi = vendor["amount_range"]
        subtotal = _make_non_round_subtotal(rng, lo, hi)
        amounts = _compute_amounts(rng, subtotal, vendor["gst_rate"])
        line_items = _build_line_items(rng, vendor["items"], amounts["subtotal"], vendor["gst_rate"])
        inv_date, due_date = rand_dates(10, 360)
        bad_gst = _corrupt_gstin(rng, vendor["gst"], mode)
        rec = _make_record(
            inv_id=inv_id,
            invoice_number=next_inv_no("BILL"),
            vendor_name=vendor["name"],
            gst_number=bad_gst,
            invoice_date=inv_date,
            due_date=due_date,
            amounts=amounts,
            expense_category=vendor["category"],
            line_items=line_items,
            fraud_types=["invalid_gst"],
            subtype=f"gst_{mode}",
            notes="Standard vendor billing.",
        )
        records.append(rec)
        inv_id += 1

    # 4. Amount inconsistencies (20) across 6 tamper modes
    tamper_modes = [
        "inflated_total",
        "tax_mismatch",
        "cgst_sgst_skew",
        "excessive_tax_rate",
        "negative_amount",
        "line_items_mismatch",
    ]
    for i in range(20):
        vendor = CLEAN_VENDORS[i % len(CLEAN_VENDORS)]
        mode = tamper_modes[i % len(tamper_modes)]
        lo, hi = vendor["amount_range"]
        subtotal = _make_non_round_subtotal(rng, lo, hi)
        base_amounts = _compute_amounts(rng, subtotal, vendor["gst_rate"])
        amounts, line_items, subtype = _apply_amount_tamper(
            rng, base_amounts, vendor["items"], vendor["gst_rate"], mode
        )
        inv_date, due_date = rand_dates(10, 360)
        rec = _make_record(
            inv_id=inv_id,
            invoice_number=next_inv_no("TAX"),
            vendor_name=vendor["name"],
            gst_number=vendor["gst"],
            invoice_date=inv_date,
            due_date=due_date,
            amounts=amounts,
            expense_category=vendor["category"],
            line_items=line_items,
            fraud_types=["amount_mismatch"],
            subtype=f"amount_{subtype}",
            notes="Revised invoice amount.",
        )
        records.append(rec)
        inv_id += 1

    # 5. Vendor anomalies (20): 10 unseen high-value vendors + 10 spike on known vendors
    for i in range(20):
        inv_date, due_date = rand_dates(20, 360)
        if i < 10:
            sv = SUSPICIOUS_NEW_VENDORS[i % len(SUSPICIOUS_NEW_VENDORS)]
            # Round high-value one-off invoice from unknown vendor
            subtotal = float(rng.choice([250000, 350000, 450000, 600000, 850000, 1100000]))
            amounts = _compute_amounts(rng, subtotal, 18)
            # Round total to realistic shell invoice
            amounts["total_amount"] = round(amounts["subtotal"] + amounts["tax_amount"], 2)
            cat = sv["category"] if sv["category"] in config.EXPENSE_CATEGORIES else "Miscellaneous"
            line_items = _build_line_items(
                rng,
                ["Urgent strategic advisory retainer", "Expedited procurement services"],
                amounts["subtotal"],
                18,
            )
            rec = _make_record(
                inv_id=inv_id,
                invoice_number=next_inv_no("INV"),
                vendor_name=f"{sv['name']} #{i+1}",
                gst_number=sv["gst"],
                invoice_date=inv_date,
                due_date=due_date,
                amounts=amounts,
                expense_category=cat,
                line_items=line_items,
                fraud_types=["vendor_anomaly"],
                subtype="unseen_high_value_vendor",
                notes="Urgent one-time vendor onboarding invoice.",
            )
        else:
            # Known vendor with extreme amount spike (8-15x normal max)
            vendor = CLEAN_VENDORS[i % len(CLEAN_VENDORS)]
            subtotal = round(vendor["amount_range"][1] * rng.uniform(8.0, 14.0), 2)
            amounts = _compute_amounts(rng, subtotal, vendor["gst_rate"])
            line_items = _build_line_items(rng, vendor["items"], amounts["subtotal"], vendor["gst_rate"])
            rec = _make_record(
                inv_id=inv_id,
                invoice_number=next_inv_no("INV"),
                vendor_name=vendor["name"],
                gst_number=vendor["gst"],
                invoice_date=inv_date,
                due_date=due_date,
                amounts=amounts,
                expense_category=vendor["category"],
                line_items=line_items,
                fraud_types=["vendor_anomaly"],
                subtype="known_vendor_amount_spike",
                notes="Off-cycle bulk billing.",
            )
        records.append(rec)
        inv_id += 1

    # 6. Combined multi-signal fraud (24): 6 each of 4 combinations
    combo_sources = rng.sample(clean_records[120:], k=12)
    combo_specs = [
        (["duplicate", "invalid_gst"], "combo_dup_gst"),
        (["invalid_gst", "amount_mismatch"], "combo_gst_amount"),
        (["amount_mismatch", "vendor_anomaly"], "combo_amount_vendor"),
        (["duplicate", "invalid_gst", "amount_mismatch", "vendor_anomaly"], "combo_all_four"),
    ]
    dup_src_idx = 0
    for fraud_types, subtype in combo_specs:
        for j in range(6):
            inv_date, due_date = rand_dates(30, 365)
            dup_of: Optional[int] = None
            if "duplicate" in fraud_types:
                src = combo_sources[dup_src_idx % len(combo_sources)]
                dup_src_idx += 1
                inv_no = src["invoice_number"]
                vendor_name = src["vendor_name"]
                gst = src["gst_number"]
                cat = src["expense_category"]
                base_amounts = {
                    "subtotal": src["subtotal"],
                    "tax_amount": src["tax_amount"],
                    "cgst": src["cgst"],
                    "sgst": src["sgst"],
                    "igst": src["igst"],
                    "total_amount": src["total_amount"],
                }
                v_items = [it["description"] for it in src["line_items"]]
                gst_rate = int(src["line_items"][0]["tax_rate"]) if src["line_items"] else 18
                dup_of = src["id"]
                if "vendor_anomaly" in fraud_types:
                    base_amounts = _compute_amounts(rng, 550000.0 + j * 50000.0, 18)
                    vendor_name = f"ShadowCombo Vendor {j+1}"
            elif "vendor_anomaly" in fraud_types:
                sv = SUSPICIOUS_NEW_VENDORS[j % len(SUSPICIOUS_NEW_VENDORS)]
                inv_no = next_inv_no("CMB")
                vendor_name = f"{sv['name']} Combo {j+1}"
                gst = sv["gst"]
                cat = "Miscellaneous"
                base_amounts = _compute_amounts(rng, 400000.0 + j * 100000.0, 18)
                v_items = ["Expedited advisory engagement", "Off-book procurement fee"]
                gst_rate = 18
            else:
                vendor = CLEAN_VENDORS[(j * 2) % len(CLEAN_VENDORS)]
                inv_no = next_inv_no("CMB")
                vendor_name = vendor["name"]
                gst = vendor["gst"]
                cat = vendor["category"]
                lo, hi = vendor["amount_range"]
                subtotal = _make_non_round_subtotal(rng, lo, hi)
                base_amounts = _compute_amounts(rng, subtotal, vendor["gst_rate"])
                v_items = vendor["items"]
                gst_rate = vendor["gst_rate"]

            if "invalid_gst" in fraud_types:
                gst = _corrupt_gstin(rng, gst, rng.choice(["invalid_state", "bad_pos14", "wrong_length"]))

            if "amount_mismatch" in fraud_types:
                amounts, line_items, _ = _apply_amount_tamper(
                    rng,
                    base_amounts,
                    v_items,
                    gst_rate,
                    rng.choice(["inflated_total", "tax_mismatch", "excessive_tax_rate"]),
                )
            else:
                amounts = base_amounts
                line_items = _build_line_items(rng, v_items, amounts["subtotal"], gst_rate)

            rec = _make_record(
                inv_id=inv_id,
                invoice_number=inv_no,
                vendor_name=vendor_name,
                gst_number=gst,
                invoice_date=inv_date,
                due_date=due_date,
                amounts=amounts,
                expense_category=cat,
                line_items=line_items,
                fraud_types=fraud_types,
                subtype=subtype,
                notes="Expedited payment requested.",
                duplicate_of_id=dup_of,
            )
            records.append(rec)
            inv_id += 1

    return records


def summarize_dataset(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return summary label counts for reporting and verification."""
    type_counts: Dict[str, int] = {}
    subtype_counts: Dict[str, int] = {}
    for rec in records:
        for ft in rec["fraud_types"]:
            type_counts[ft] = type_counts.get(ft, 0) + 1
        st = rec["fraud_subtype"]
        subtype_counts[st] = subtype_counts.get(st, 0) + 1
    return {
        "total": len(records),
        "clean": sum(1 for r in records if not r["is_fraud"]),
        "fraud": sum(1 for r in records if r["is_fraud"]),
        "label_counts": dict(sorted(type_counts.items())),
        "subtype_counts": dict(sorted(subtype_counts.items())),
    }


def save_dataset(
    records: List[Dict[str, Any]],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
) -> Tuple[Path, Path]:
    """Save JSON (full records + metadata) and CSV (matching /api/upload-csv)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "synthetic_invoices.json"
    csv_path = output_dir / "synthetic_invoices.csv"

    payload = {
        "metadata": {
            "is_synthetic": True,
            "description": (
                "SYNTHETIC labelled invoice dataset generated deterministically for "
                "Invexa-AI evaluation. Not real financial data."
            ),
            "seed": seed,
            "summary": summarize_dataset(records),
        },
        "invoices": records,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "id",
        "invoice_number",
        "vendor_name",
        "gst_number",
        "invoice_date",
        "due_date",
        "subtotal",
        "tax_amount",
        "cgst",
        "sgst",
        "igst",
        "total_amount",
        "expense_category",
        "is_fraud",
        "fraud_types",
        "fraud_subtype",
        "duplicate_of_id",
        "is_synthetic",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k) for k in csv_fields}
            row["fraud_types"] = ";".join(rec["fraud_types"])
            writer.writerow(row)

    return json_path, csv_path


def load_dataset(path: Path = DEFAULT_OUTPUT_DIR / "synthetic_invoices.json") -> List[Dict[str, Any]]:
    """Load generated synthetic invoices from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["invoices"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labelled SYNTHETIC invoice dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    records = generate_dataset(seed=args.seed)
    json_path, csv_path = save_dataset(records, output_dir=args.output_dir, seed=args.seed)
    summary = summarize_dataset(records)

    print(f"SYNTHETIC dataset generated (seed={args.seed})")
    print(f"  Total: {summary['total']} (clean={summary['clean']}, fraud={summary['fraud']})")
    print(f"  Label counts: {summary['label_counts']}")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
