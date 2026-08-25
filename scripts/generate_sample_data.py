"""
Sample Invoice Generator — creates realistic synthetic invoices
as images for testing the entire processing pipeline.

Generates invoices with:
  - Random vendors (Indian companies)
  - Valid / invalid GST numbers
  - Correct and intentionally mismatched amounts
  - Various expense categories
  - Some duplicate invoices
"""

import os
import random
import string
from pathlib import Path
from typing import List, Dict, Any, Tuple
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont
from loguru import logger
from faker import Faker

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

fake = Faker("en_IN")  # Indian locale for realistic names


# ============================
# Vendor Database
# ============================

VENDORS = [
    {"name": "TechVista Solutions Pvt Ltd", "gst": "27AADCT1234F1Z5", "category": "Software & Subscriptions"},
    {"name": "Bharat Office Supplies Co", "gst": "29AADCB5678G1Z3", "category": "Office Supplies"},
    {"name": "CloudNine Hosting Services", "gst": "06AADCC9012H1Z1", "category": "Software & Subscriptions"},
    {"name": "Green Earth Utilities", "gst": "07AAECG3456I1Z9", "category": "Utilities"},
    {"name": "SpiceRoute Catering Services", "gst": "33AADCS7890J1Z7", "category": "Food & Dining"},
    {"name": "Velocity Travels & Tours", "gst": "09AADCV2345K1Z5", "category": "Travel"},
    {"name": "Pinnacle Marketing Agency", "gst": "27AADCP6789L1Z3", "category": "Marketing"},
    {"name": "Evergreen Maintenance Corp", "gst": "24AADCE1234M1Z1", "category": "Maintenance"},
    {"name": "DataStream Telecom Ltd", "gst": "07AADCD5678N1Z9", "category": "Telecommunications"},
    {"name": "Summit Legal Advisors LLP", "gst": "29AADCS9012O1Z7", "category": "Professional Services"},
    {"name": "NexGen IT Solutions", "gst": "27AADCN3456P1Z5", "category": "Software & Subscriptions"},
    {"name": "FreshBite Foods Pvt Ltd", "gst": "33AADCF7890Q1Z3", "category": "Food & Dining"},
    {"name": "SafeGuard Security Services", "gst": "06AADCS2345R1Z1", "category": "Professional Services"},
    {"name": "PowerGrid Electricals", "gst": "09AADCP6789S1Z9", "category": "Utilities"},
    {"name": "UrbanMove Logistics", "gst": "24AADCU1234T1Z7", "category": "Travel"},
]

# Suspicious vendor (for fraud testing)
SUSPICIOUS_VENDORS = [
    {"name": "XYZ Enterprises", "gst": "99ZZZZ9999Z9Z9", "category": "Miscellaneous"},
    {"name": "Quick Cash Solutions", "gst": "00AAAAA0000A0A0", "category": "Miscellaneous"},
]


def generate_invoice_number() -> str:
    """Generate a realistic invoice number."""
    prefix = random.choice(["INV", "BILL", "REC", "TAX"])
    year = random.choice(["2024", "2025", "2026"])
    seq = f"{random.randint(1, 9999):04d}"
    return f"{prefix}-{year}-{seq}"


def generate_date(start_year: int = 2024, end_year: int = 2026) -> str:
    """Generate a random date string."""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 3, 31)
    delta = end - start
    random_date = start + timedelta(days=random.randint(0, delta.days))
    return random_date.strftime("%d/%m/%Y")


def generate_amounts(tamper: bool = False) -> Dict[str, float]:
    """Generate invoice amounts with optional tampering."""
    subtotal = round(random.uniform(500, 250000), 2)
    
    # GST rate
    gst_rate = random.choice([5, 12, 18, 28])
    tax_amount = round(subtotal * gst_rate / 100, 2)
    
    if gst_rate in [5, 12, 18, 28] and random.random() > 0.3:
        # Intra-state: split into CGST + SGST
        cgst = round(tax_amount / 2, 2)
        sgst = cgst
        igst = 0
    else:
        cgst = 0
        sgst = 0
        igst = tax_amount

    total = round(subtotal + tax_amount, 2)

    if tamper:
        # Introduce deliberate mismatches
        tamper_type = random.choice(["total", "tax", "cgst_sgst"])
        if tamper_type == "total":
            total = round(total * random.uniform(1.05, 1.3), 2)  # Inflate total
        elif tamper_type == "tax":
            tax_amount = round(tax_amount * 1.5, 2)  # Inflate tax
        elif tamper_type == "cgst_sgst":
            if cgst > 0:
                cgst = round(cgst * 1.8, 2)  # Make CGST ≠ SGST

    return {
        "subtotal": subtotal,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "tax_amount": tax_amount,
        "total": total,
        "gst_rate": gst_rate,
    }


def render_invoice_image(data: Dict[str, Any], output_path: str):
    """
    Render an invoice as a PNG image.
    
    Creates a realistic-looking invoice with all fields laid out
    in a standard format.
    """
    width, height = 800, 1100
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Use default font (works on all systems)
    try:
        font_large = ImageFont.truetype("arial.ttf", 24)
        font_medium = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 13)
        font_bold = ImageFont.truetype("arialbd.ttf", 18)
    except OSError:
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large
        font_bold = font_large

    y = 30

    # --- Header ---
    draw.rectangle([(0, 0), (width, 80)], fill="#1a237e")
    draw.text((30, 25), data["vendor_name"], font=font_large, fill="#FFFFFF")
    y = 90

    # --- GST and Contact ---
    draw.text((30, y), f"GSTIN: {data['gst_number']}", font=font_small, fill="#333333")
    y += 20
    draw.text((30, y), f"Address: {fake.address().replace(chr(10), ', ')}", font=font_small, fill="#666666")
    y += 30

    # --- Separator ---
    draw.line([(20, y), (width - 20, y)], fill="#1a237e", width=2)
    y += 15

    # --- Invoice Title ---
    draw.text((width // 2 - 60, y), "TAX INVOICE", font=font_bold, fill="#1a237e")
    y += 35

    # --- Invoice Details ---
    details = [
        ("Invoice No:", data["invoice_number"]),
        ("Date:", data["date"]),
        ("Due Date:", data.get("due_date", "N/A")),
    ]
    for label, value in details:
        draw.text((30, y), label, font=font_medium, fill="#333333")
        draw.text((200, y), str(value), font=font_medium, fill="#000000")
        y += 25
    y += 10

    # --- Bill To ---
    draw.text((30, y), "Bill To:", font=font_bold, fill="#1a237e")
    y += 25
    draw.text((30, y), fake.company(), font=font_medium, fill="#333333")
    y += 22
    draw.text((30, y), fake.address().split("\n")[0], font=font_small, fill="#666666")
    y += 30

    # --- Table Header ---
    draw.rectangle([(20, y), (width - 20, y + 30)], fill="#e8eaf6")
    headers = ["Description", "Qty", "Rate", "Amount"]
    x_positions = [30, 400, 520, 650]
    for header, x in zip(headers, x_positions):
        draw.text((x, y + 7), header, font=font_medium, fill="#1a237e")
    y += 35

    # --- Line Items ---
    num_items = random.randint(1, 5)
    items_total = 0
    item_descriptions = [
        "Consulting Services", "Software License", "Hardware Equipment",
        "Annual Maintenance", "Cloud Hosting", "Training Session",
        "Legal Advisory", "Marketing Campaign", "Office Furniture",
        "Network Setup", "Data Migration", "Security Audit",
    ]
    
    for i in range(num_items):
        desc = random.choice(item_descriptions)
        qty = random.randint(1, 10)
        rate = round(data["amounts"]["subtotal"] / num_items / qty, 2)
        amount = round(qty * rate, 2)
        items_total += amount

        draw.text((30, y), desc, font=font_small, fill="#333333")
        draw.text((400, y), str(qty), font=font_small, fill="#333333")
        draw.text((520, y), f"₹{rate:,.2f}", font=font_small, fill="#333333")
        draw.text((650, y), f"₹{amount:,.2f}", font=font_small, fill="#333333")
        y += 22

    y += 10
    draw.line([(20, y), (width - 20, y)], fill="#ccc", width=1)
    y += 15

    # --- Totals ---
    amounts = data["amounts"]
    totals = [
        ("Sub Total:", f"₹{amounts['subtotal']:,.2f}"),
    ]
    if amounts["cgst"] > 0:
        totals.append((f"CGST @ {amounts['gst_rate']//2}%:", f"₹{amounts['cgst']:,.2f}"))
        totals.append((f"SGST @ {amounts['gst_rate']//2}%:", f"₹{amounts['sgst']:,.2f}"))
    if amounts["igst"] > 0:
        totals.append((f"IGST @ {amounts['gst_rate']}%:", f"₹{amounts['igst']:,.2f}"))
    totals.append(("Tax Amount:", f"₹{amounts['tax_amount']:,.2f}"))

    for label, value in totals:
        draw.text((500, y), label, font=font_medium, fill="#333333")
        draw.text((650, y), value, font=font_medium, fill="#333333")
        y += 22

    y += 5
    draw.rectangle([(490, y), (width - 20, y + 30)], fill="#1a237e")
    draw.text((500, y + 5), "TOTAL:", font=font_bold, fill="#FFFFFF")
    draw.text((650, y + 5), f"₹{amounts['total']:,.2f}", font=font_bold, fill="#FFFFFF")
    y += 50

    # --- Footer ---
    draw.line([(20, y), (width - 20, y)], fill="#ccc", width=1)
    y += 15
    draw.text((30, y), "Thank you for your business!", font=font_medium, fill="#666666")
    y += 25
    draw.text((30, y), "Payment Terms: Net 30 Days", font=font_small, fill="#999999")
    y += 18
    draw.text((30, y), "Bank: HDFC Bank | A/C: 12345678901234 | IFSC: HDFC0001234", font=font_small, fill="#999999")

    # Save
    img.save(output_path, "PNG")


def generate_sample_dataset(
    num_invoices: int = 50,
    output_dir: str = None,
    include_fraud: bool = True,
) -> List[Dict[str, Any]]:
    """
    Generate a complete sample dataset of invoice images.
    
    Args:
        num_invoices: Number of invoices to generate.
        output_dir: Directory to save images.
        include_fraud: Include fraudulent invoices.
        
    Returns:
        List of invoice metadata dictionaries.
    """
    output_dir = output_dir or str(config.SAMPLE_DIR)
    os.makedirs(output_dir, exist_ok=True)

    invoices = []
    duplicate_pool = []

    for i in range(num_invoices):
        # Decide if this should be fraudulent
        is_fraud = include_fraud and random.random() < 0.15  # 15% fraud rate
        is_duplicate = include_fraud and random.random() < 0.08  # 8% duplicate rate

        if is_duplicate and duplicate_pool:
            # Create a duplicate of an existing invoice
            original = random.choice(duplicate_pool).copy()
            data = original.copy()
            data["is_duplicate"] = True
            data["original_id"] = original.get("index", 0)
            # Slightly modify the date or keep same
            if random.random() > 0.5:
                data["date"] = generate_date()
        else:
            # Generate fresh invoice
            if is_fraud and random.random() < 0.3:
                vendor = random.choice(SUSPICIOUS_VENDORS)
            else:
                vendor = random.choice(VENDORS)

            tamper = is_fraud and random.random() < 0.5

            data = {
                "index": i,
                "vendor_name": vendor["name"],
                "gst_number": vendor["gst"],
                "category": vendor["category"],
                "invoice_number": generate_invoice_number(),
                "date": generate_date(),
                "due_date": generate_date(2026, 2026),
                "amounts": generate_amounts(tamper=tamper),
                "is_fraud": is_fraud,
                "is_duplicate": False,
                "is_tampered": tamper,
            }

        # Render image
        filename = f"invoice_{i:03d}.png"
        filepath = os.path.join(output_dir, filename)
        render_invoice_image(data, filepath)

        data["file_name"] = filename
        data["file_path"] = filepath
        invoices.append(data)

        # Add to duplicate pool
        if not data.get("is_duplicate"):
            duplicate_pool.append(data)

        if (i + 1) % 10 == 0:
            logger.info(f"Generated {i + 1}/{num_invoices} invoices")

    # Generate metadata CSV
    import csv
    meta_path = os.path.join(output_dir, "metadata.csv")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file_name", "vendor_name", "invoice_number", "date",
            "category", "gst_number", "subtotal", "tax_amount",
            "total", "is_fraud", "is_duplicate", "is_tampered",
        ])
        writer.writeheader()
        for inv in invoices:
            writer.writerow({
                "file_name": inv["file_name"],
                "vendor_name": inv["vendor_name"],
                "invoice_number": inv["invoice_number"],
                "date": inv["date"],
                "category": inv["category"],
                "gst_number": inv["gst_number"],
                "subtotal": inv["amounts"]["subtotal"],
                "tax_amount": inv["amounts"]["tax_amount"],
                "total": inv["amounts"]["total"],
                "is_fraud": inv.get("is_fraud", False),
                "is_duplicate": inv.get("is_duplicate", False),
                "is_tampered": inv.get("is_tampered", False),
            })

    logger.info(
        f"✅ Generated {num_invoices} sample invoices in {output_dir}\n"
        f"   Metadata saved to {meta_path}"
    )
    return invoices


if __name__ == "__main__":
    print("🧾 Generating sample invoice dataset...")
    invoices = generate_sample_dataset(num_invoices=50)
    print(f"✅ Done! Generated {len(invoices)} invoices.")
    print(f"   Fraud invoices: {sum(1 for i in invoices if i.get('is_fraud'))}")
    print(f"   Duplicate invoices: {sum(1 for i in invoices if i.get('is_duplicate'))}")
    print(f"   Tampered invoices: {sum(1 for i in invoices if i.get('is_tampered'))}")
