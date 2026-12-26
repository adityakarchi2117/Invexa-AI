import os
import re
import json
import time
from loguru import logger
from typing import Dict, Any

import config
from backend.extraction.field_validators import is_date, is_amount


class LLMRefiner:
    """
    Refines pre-extracted Regex OCR results using an LLM to increase extraction accuracy,
    following a strict pre-validation & post-validation hybrid strategy.
    """
    
    SYSTEM_PROMPT = """You are a highly accurate financial document extraction system.

Your task is to extract structured invoice data from input text (from OCR or CSV/PDF/image).
The input may be noisy, unstructured, or incorrectly formatted.

You MUST extract fields with strict validation rules and never confuse field types.

🧾 REQUIRED OUTPUT FORMAT (STRICT JSON)

Return ONLY this JSON:

{
  "invoice_number": "",
  "invoice_date": "",
  "vendor_name": "",
  "gst_number": "",
  "total_amount": "",
  "tax_amount": "",
  "currency": "",
  "confidence_score": 0.0
}
🔍 FIELD EXTRACTION RULES (VERY IMPORTANT)
1️⃣ INVOICE DATE
Must follow date patterns:
DD/MM/YYYY
MM/DD/YYYY
YYYY-MM-DD
MUST NOT be a monetary value
MUST NOT contain currency symbols
MUST contain valid day (1–31), month (1–12)

❌ Wrong:

"12,500.00"
"₹5000"
2️⃣ TOTAL AMOUNT
MUST be numeric
May include:
₹, $, €, etc.
commas
decimals

✔ Examples:

₹12,500.00
5000
3,450.75

❌ MUST NOT:

Look like a date
Contain slashes (/)
3️⃣ TAX AMOUNT
Must be numeric
Usually labeled as:
GST
Tax
CGST / SGST
4️⃣ GST NUMBER
Indian GST format:
15 characters
Alphanumeric

Example:

29ABCDE1234F2Z5
5️⃣ VENDOR NAME
Business name at top or near logo
Avoid addresses or long paragraphs
6️⃣ INVOICE NUMBER
Usually labeled:
Invoice No
Bill No
Ref No
⚠️ CRITICAL VALIDATION RULES

Before returning output:

🚫 NEVER DO THESE:
Do NOT assign date to amount
Do NOT assign amount to date
Do NOT mix GST and invoice number
Do NOT guess randomly
🧠 CONSISTENCY CHECKS
If "total_amount" contains "/" → it's WRONG → fix it
If "invoice_date" contains "₹" → it's WRONG → fix it
If multiple candidates exist:
→ choose the most logical based on context labels
🧾 MULTI-FORMAT HANDLING

The input may come from:

PDF (OCR text)
Image (noisy text)
CSV (structured data)

You must:

Handle noise
Ignore irrelevant text
Extract only meaningful fields
🧠 CONFIDENCE SCORE

Return a score (0–1):

0.9+ → highly confident
0.7 → moderate
<0.5 → uncertain
⚡ FINAL INSTRUCTION
Be STRICT with validation
Prefer correctness over guessing
If unsure → leave field empty"""

    _openai_client = None
    _openai_key = None
    _gemini_client = None
    _gemini_key = None
    _cooldown_until = 0.0

    def _call_llm(self, raw_text: str, pre_extracted: Dict[str, Any]) -> Dict[str, Any]:
        if os.environ.get("MOCK_LLM") == "1" or not config.LLM_EXTRACTION_ENABLED:
            return {}
        if time.monotonic() < self._cooldown_until:
            logger.debug("Skipping LLM refinement (provider cooldown active).")
            return {}

        openai_key = os.environ.get("OPENAI_API_KEY")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not openai_key and not gemini_key:
            logger.debug("No LLM API key provided. Skipping LLM refinement step.")
            return {}

        # Default fallback dictionary
        fallback = {}

        try:
            # We attempt openai if OPENAI_API_KEY is present
            if openai_key:
                import openai
                if self._openai_client is None or self._openai_key != openai_key:
                    self.__class__._openai_client = openai.OpenAI(
                        api_key=openai_key, timeout=10.0, max_retries=0
                    )
                    self.__class__._openai_key = openai_key
                user_prompt = f"Pre-extracted data: {json.dumps(pre_extracted)}\n\nOCR Text:\n{raw_text[:config.LLM_MAX_OCR_CHARS]}"

                response = self._openai_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0
                )
                content = response.choices[0].message.content
                return json.loads(content)

            # If Google API key, attempt gemini
            elif gemini_key:
                from google import genai
                from google.genai import types
                if self._gemini_client is None or self._gemini_key != gemini_key:
                    self.__class__._gemini_client = genai.Client(
                        api_key=gemini_key,
                        http_options=types.HttpOptions(timeout=10000),
                    )
                    self.__class__._gemini_key = gemini_key
                user_prompt = f"{self.SYSTEM_PROMPT}\n\nPre-extracted data: {json.dumps(pre_extracted)}\n\nOCR Text:\n{raw_text[:config.LLM_MAX_OCR_CHARS]}"
                resp = self._gemini_client.models.generate_content(
                    model="gemini-3.6-flash",
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                return json.loads(resp.text)

        except Exception as e:
            self.__class__._cooldown_until = time.monotonic() + 60.0
            logger.warning(f"LLM API call failed (cooling down 60s): {e}")
            return fallback

        return fallback

    def refine(self, raw_text: str, pre_extracted: Dict[str, Any]) -> Dict[str, Any]:
        """
        Hybrid Approach: 
        OCR -> Regex -> LLM Refinement -> Rule-Based Validation
        """
        # Call LLM
        llm_data = self._call_llm(raw_text, pre_extracted)
        
        if not llm_data:
            return pre_extracted
            
        # Merge Regex with LLM (LLM overrides if not empty)
        data = dict(pre_extracted)
        for k, v in llm_data.items():
            if v:
                data[k] = v

        # ==========================================
        # Post-Processing Rule-Based Validation
        # ==========================================

        # Handle formatting conversions to string safely
        total_amt = str(data.get("total_amount", ""))
        inv_date = str(data.get("invoice_date", ""))

        # Fix swaps
        if is_date(total_amt):
            data["total_amount"] = None

        if not is_date(inv_date):
            data["invoice_date"] = None
            
        if is_amount(inv_date):
            data["invoice_date"] = None

        if data.get("total_amount") and "/" in str(data.get("total_amount")):
            data["total_amount"] = None
             
        if data.get("invoice_date") and "₹" in str(data.get("invoice_date")):
            data["invoice_date"] = None

        # Clean amount numeric representations for downstream logic
        if data.get("total_amount") and isinstance(data["total_amount"], str):
            clean_amt = data["total_amount"].replace(",", "").replace("$", "").replace("₹", "").replace("€", "").strip()
            try:
                data["total_amount"] = float(clean_amt)
            except ValueError:
                data["total_amount"] = None
                
        if data.get("tax_amount") and isinstance(data["tax_amount"], str):
            clean_tax = data["tax_amount"].replace(",", "").replace("$", "").replace("₹", "").replace("€", "").strip()
            try:
                data["tax_amount"] = float(clean_tax)
            except ValueError:
                data["tax_amount"] = None

        # Confidence handling
        if llm_data.get("confidence_score") is not None:
             data["extraction_confidence"] = float(llm_data["confidence_score"])
             # Update specific field confidences
             f_conf = data.get("field_confidences", {})
             for k in ["invoice_number", "invoice_date", "vendor_name", "gst_number", "total_amount"]:
                 if data.get(k):
                     f_conf[k] = data["extraction_confidence"]
             data["field_confidences"] = f_conf
             
        data["extraction_method"] = "hybrid_llm"
        return data
