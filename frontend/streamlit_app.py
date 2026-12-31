"""
Streamlit Frontend — Intelligent Invoice Processing System v2.0

A premium, dark-themed multi-page dashboard for:
  1. Invoice Upload & Processing (single + bulk)
  2. Extracted Data Viewer with export
  3. Fraud Detection Dashboard with confidence visualization
  4. Analytics Dashboard with vendor clustering
  5. AI Chat Interface (RAG)
  6. System Metrics & Performance

Run with: streamlit run frontend/streamlit_app.py
"""

import os
import sys
import time
import io
import threading
import urllib.parse
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ============================
# Page Configuration
# ============================

st.set_page_config(
    page_title="Invexa-AI — Intelligent Invoice Processing",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================
# API Configuration & Cloud Auto-Start
# ============================

_SECRET_ENV_KEYS = (
    "API_BASE",
    "API_PORT",
    "API_HOST",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "LLM_EXTRACTION_ENABLED",
    "LLM_CONFIDENCE_THRESHOLD",
    "LLM_MAX_OCR_CHARS",
    "EMBEDDING_MODEL",
    "CLASSIFIER_MODEL_PATH",
    "FAISS_INDEX_PATH",
    "LOG_LEVEL",
    "LOG_FILE",
    "AUTH_ENABLED",
    "INVEXA_SECRET_KEY",
    "INVEXA_ENCRYPTION_KEY",
    "API_KEY",
    "DATABASE_URL",
    "AUTO_START_BACKEND",
    "PREWARM_EMBEDDINGS",
    "QUERY_EMBED_CACHE_SIZE",
    "RATE_LIMIT_PER_MINUTE",
    "MAX_UPLOAD_BYTES",
)


def _sync_streamlit_secrets() -> None:
    """Copy known Streamlit Cloud secrets into os.environ when not already set."""
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in _SECRET_ENV_KEYS:
        if key not in os.environ and key in secrets:
            val = secrets[key]
            if isinstance(val, bool):
                os.environ[key] = "true" if val else "false"
            elif val is not None:
                os.environ[key] = str(val)


_sync_streamlit_secrets()
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000").rstrip("/")


def _is_backend_healthy(base_url: str, timeout: float = 1.5) -> bool:
    try:
        r = requests.get(f"{base_url}/api/health", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


@st.cache_resource(show_spinner="Starting embedded FastAPI backend...")
def _ensure_embedded_backend(base_url: str) -> tuple[bool, str]:
    """
    On standalone hosts like Streamlit Community Cloud (where only Streamlit runs),
    launch the FastAPI backend once in a daemon thread on localhost so the app
    works out of the box. Skipped automatically if an external API_BASE is set
    or a backend is already responding.
    """
    if _is_backend_healthy(base_url):
        return True, ""

    if os.getenv("AUTO_START_BACKEND", "true").lower() not in ("true", "1", "yes"):
        return False, "AUTO_START_BACKEND is disabled and API_BASE is unreachable."

    parsed = urllib.parse.urlparse(base_url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        return False, f"External API_BASE ({base_url}) is unreachable."

    port = parsed.port or 8000
    # Keep memory footprint lean on constrained cloud containers (e.g., Streamlit Cloud)
    os.environ.setdefault("PREWARM_EMBEDDINGS", "false")
    error_holder = {"msg": ""}

    def _run_uvicorn() -> None:
        try:
            import uvicorn
            from backend.api.main import app as fastapi_app

            cfg = uvicorn.Config(
                fastapi_app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(cfg)
            server.run()
        except Exception as exc:
            error_holder["msg"] = f"{type(exc).__name__}: {exc}"

    t = threading.Thread(target=_run_uvicorn, daemon=True, name="embedded-fastapi")
    t.start()

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _is_backend_healthy(base_url, timeout=1.0):
            return True, ""
        if error_holder["msg"]:
            return False, error_holder["msg"]
        time.sleep(0.5)

    return False, error_holder["msg"] or f"Timed out waiting for embedded backend on port {port}."


_backend_ok, _backend_err = _ensure_embedded_backend(API_BASE)
if not _backend_ok:
    st.warning(
        f"⚠️ Embedded FastAPI backend did not start (`{_backend_err}`). "
        f"You can also deploy the FastAPI backend separately and set `API_BASE` in **Settings → Secrets**."
    )


def _build_http_session() -> requests.Session:
    """Create a resilient HTTP session with retries for transient backend errors."""
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "DELETE"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


HTTP = _build_http_session()


# ============================
# Custom CSS — Premium Dark Theme
# ============================

st.markdown("""
<style>
    /* === Import Google Font === */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* === Hide Sidebar entirely to enforce modern centralized layout === */
    [data-testid="collapsedControl"] { display: none; }
    section[data-testid="stSidebar"] { display: none !important; }
    
    /* === Global Styles === */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* === Sidebar === */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }

    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li {
        color: #e0e0ff !important;
    }

    /* === Metric Cards === */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5a 100%);
        border: 1px solid rgba(100, 100, 255, 0.15);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    [data-testid="stMetricValue"] {
        font-weight: 700;
        font-size: 2rem !important;
    }

    /* === Radio as Tabs === */
    div.row-widget.stRadio > div {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 10px;
        justify-content: center;
        background: rgba(30, 30, 63, 0.6);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(100, 100, 255, 0.1);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    div.row-widget.stRadio label {
        background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5a 100%);
        padding: 10px 20px;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.3s ease;
        border: 1px solid rgba(100, 100, 255, 0.2);
    }
    
    div.row-widget.stRadio label:hover {
        background: linear-gradient(135deg, #2a2a5a 0%, #3a3a7a 100%);
        border-color: rgba(100, 100, 255, 0.5);
    }
    
    /* Active state for Radio as Tabs handled natively by Streamlit's div, but we can target checked */
    div.row-widget.stRadio label[data-checked="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border-color: transparent;
        box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
    }

    /* === Tabs (for specific pages) === */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 30, 63, 0.6);
        border-radius: 10px;
        padding: 10px 20px;
        border: 1px solid rgba(100, 100, 255, 0.1);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }

    /* === File Uploader === */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(100, 100, 255, 0.3);
        border-radius: 16px;
        padding: 20px;
    }

    /* === Cards === */
    .invoice-card {
        background: linear-gradient(135deg, #1e1e3f 0%, #252550 100%);
        border-radius: 16px;
        padding: 24px;
        margin: 10px 0;
        border: 1px solid rgba(100, 100, 255, 0.15);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }

    .fraud-high {
        border-left: 4px solid #ff4757;
        background: linear-gradient(135deg, #2d1f2f 0%, #3d1f2f 100%);
    }

    .fraud-medium {
        border-left: 4px solid #ffa502;
        background: linear-gradient(135deg, #2d2a1f 0%, #3d3a1f 100%);
    }

    .fraud-low {
        border-left: 4px solid #2ed573;
        background: linear-gradient(135deg, #1f2d1f 0%, #1f3d2f 100%);
    }

    /* === Chat Messages === */
    .chat-user {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px 16px 4px 16px;
        padding: 14px 20px;
        margin: 8px 0;
        color: white;
        max-width: 80%;
        margin-left: auto;
    }

    .chat-bot {
        background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5a 100%);
        border-radius: 16px 16px 16px 4px;
        padding: 14px 20px;
        margin: 8px 0;
        border: 1px solid rgba(100, 100, 255, 0.15);
        max-width: 85%;
    }

    /* === Headers === */
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    .sub-header {
        font-size: 1.1rem;
        color: #9999cc;
        margin-bottom: 2rem;
    }

    /* === Status Badges === */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }

    .badge-danger {
        background: rgba(255, 71, 87, 0.2);
        color: #ff6b81;
        border: 1px solid rgba(255, 71, 87, 0.3);
    }

    .badge-warning {
        background: rgba(255, 165, 2, 0.2);
        color: #ffbe76;
        border: 1px solid rgba(255, 165, 2, 0.3);
    }

    .badge-success {
        background: rgba(46, 213, 115, 0.2);
        color: #7bed9f;
        border: 1px solid rgba(46, 213, 115, 0.3);
    }

    /* === Divider === */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, #764ba2, transparent);
        margin: 20px 0;
        border: none;
    }

    /* === Animated Glow Effect === */
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 5px rgba(102, 126, 234, 0.3); }
        50% { box-shadow: 0 0 20px rgba(102, 126, 234, 0.6); }
    }

    .glow-card {
        animation: glow 3s ease-in-out infinite;
    }

    /* === Confidence Gauge === */
    .confidence-bar {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        height: 12px;
        overflow: hidden;
        margin: 4px 0;
    }

    .confidence-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }

    .confidence-high { background: linear-gradient(90deg, #2ed573, #7bed9f); }
    .confidence-medium { background: linear-gradient(90deg, #ffa502, #ffbe76); }
    .confidence-low { background: linear-gradient(90deg, #ff4757, #ff6b81); }
</style>
""", unsafe_allow_html=True)


# ============================
# Helper Functions
# ============================

def _get_auth_headers() -> dict:
    """Attach optional Bearer token or X-API-Key header when authenticated."""
    headers = {}
    token = st.session_state.get("invexa_auth_token", "").strip()
    api_key = st.session_state.get("invexa_api_key", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    elif api_key:
        headers["X-API-Key"] = api_key
    return headers


def api_call(endpoint: str, method: str = "GET", **kwargs):
    """Make an API call to the FastAPI backend."""
    url = f"{API_BASE}{endpoint}"
    headers = {**_get_auth_headers(), **(kwargs.get("headers") or {})}
    try:
        if method == "GET":
            resp = HTTP.get(url, params=kwargs.get("params"), headers=headers, timeout=60)
        elif method == "POST":
            if "files" in kwargs:
                resp = HTTP.post(url, files=kwargs["files"], headers=headers, timeout=120)
            else:
                resp = HTTP.post(url, json=kwargs.get("json"), headers=headers, timeout=60)
        elif method == "PATCH":
            resp = HTTP.patch(url, json=kwargs.get("json"), headers=headers, timeout=60)
        elif method == "DELETE":
            resp = HTTP.delete(url, headers=headers, timeout=30)
        else:
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"⚠️ Cannot connect to the API server at `{API_BASE}`. Make sure the FastAPI backend is running or set `API_BASE` in Streamlit Secrets.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"API Error: {e.response.status_code} — {e.response.text}")
        return None
    except Exception as e:
        st.error(f"Request failed: {str(e)}")
        return None


def api_download(endpoint: str) -> bytes:
    """Download file from API."""
    url = f"{API_BASE}{endpoint}"
    try:
        resp = HTTP.get(url, headers=_get_auth_headers(), timeout=60)
        resp.raise_for_status()
        return resp.content
    except Exception as e:
        st.error(f"Download failed: {str(e)}")
        return None


def get_risk_badge(score: float) -> str:
    """Return HTML badge for risk level."""
    if score >= 0.7:
        return '<span class="badge badge-danger">🔴 HIGH RISK</span>'
    elif score >= 0.4:
        return '<span class="badge badge-warning">🟡 MEDIUM RISK</span>'
    else:
        return '<span class="badge badge-success">🟢 LOW RISK</span>'


def format_currency(amount) -> str:
    """Format amount as Indian currency."""
    if amount is None:
        return "N/A"
    return f"₹{amount:,.2f}"


def confidence_bar(value: float, label: str = "") -> str:
    """Generate HTML confidence bar."""
    pct = value * 100
    cls = "confidence-high" if pct >= 70 else ("confidence-medium" if pct >= 40 else "confidence-low")
    return f"""
    <div style="margin: 4px 0;">
        <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#9999cc;">
            <span>{label}</span><span>{pct:.1f}%</span>
        </div>
        <div class="confidence-bar">
            <div class="confidence-fill {cls}" style="width: {pct}%;"></div>
        </div>
    </div>
    """


def _auth_cache_scope() -> str:
    """Hash active credential so st.cache_data never leaks responses across users/tenants."""
    import hashlib
    raw = st.session_state.get("invexa_auth_token", "") or st.session_state.get("invexa_api_key", "")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12] if raw else "anon"


@st.cache_data(ttl=20)
def _cached_api_get_scoped(endpoint: str, params: tuple, auth_scope: str):
    payload = dict(params) if params else None
    return api_call(endpoint, params=payload)


def cached_api_get(endpoint: str, params: tuple = ()):
    """Cache read-only API GET responses scoped strictly to the current user/credential."""
    return _cached_api_get_scoped(endpoint, params, _auth_cache_scope())


# ============================
# Main Header & Quick Actions
# ============================

st.markdown('<p class="main-header" style="font-size:2.8rem; text-align:center;">🧾 Invexa-AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header" style="text-align:center;">Intelligent Invoice Processing v2.0</p>', unsafe_allow_html=True)

# Settings & Export Expander
with st.expander("⚙️ System Tools & Quick Actions", expanded=False):
    col_stat1, col_stat2, col_div, col_ex1, col_ex2, col_clear = st.columns([1.5, 1.5, 0.5, 1, 1, 1])
    
    stats = cached_api_get("/api/analytics")
    if stats and "summary" in stats:
        s = stats["summary"]
        with col_stat1:
            st.markdown(f"**Processed Invoices:** {s.get('total_invoices', 0)}")
            st.markdown(f"**Total Value:** {format_currency(s.get('total_amount', 0))}")
        with col_stat2:
            st.markdown(f"**Flagged for Fraud:** {s.get('flagged_count', 0)}")
            st.markdown(f"**High Risk:** {s.get('high_risk_count', 0)}")
    
    with col_ex1:
        if st.button("📄 Export CSV", use_container_width=True):
            data = api_download("/api/export?format=csv")
            if data:
                st.download_button("⬇️ Download CSV", data, "invoices.csv", "text/csv", key="dl_csv")
    with col_ex2:
        if st.button("📊 Export Excel", use_container_width=True):
            data = api_download("/api/export?format=excel")
            if data:
                st.download_button("⬇️ Download Excel", data, "invoices.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_xlsx")
    with col_clear:
        if st.button("🗑️ Clear All Data", use_container_width=True, help="Wipes all invoices, embeddings, and analytics"):
            with st.spinner("Deleting..."):
                res = api_call("/api/invoices", method="DELETE")
                if res and res.get("status") == "success":
                    st.cache_data.clear()
                    st.success("All data cleared successfully!")
                    time.sleep(1)
                    st.rerun()

    # --- System Diagnostics Status ---
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### 🩺 System Diagnostics")

    diag = api_call("/api/diagnostics")
    if diag:
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.markdown("**OCR Engines**")
            st.markdown(f"{'✅' if diag.get('easyocr_available') else '❌'} EasyOCR")
            st.markdown(f"{'✅' if diag.get('tesseract_available') else '❌'} Tesseract")
        with d2:
            st.markdown("**Dependencies**")
            st.markdown(f"{'✅' if diag.get('pdf_support') else '❌'} PDF Support (PyMuPDF)")
            st.markdown(f"{'✅' if diag.get('faiss_available') else '❌'} FAISS Vector Search")
            st.markdown(f"{'✅' if diag.get('torch_available') else '❌'} PyTorch (Autoencoder)")
        with d3:
            st.markdown("**LLM API Keys**")
            st.markdown(f"{'✅' if diag.get('groq_key_set') else '❌'} Groq API Key")
            st.markdown(f"{'✅' if diag.get('openai_key_set') else '❌'} OpenAI API Key")
            st.markdown(f"{'✅' if diag.get('gemini_key_set') else '❌'} Gemini API Key")
        with d4:
            mode = diag.get("llm_extraction_mode", "local_regex")
            mode_labels = {
                "groq_llm": "🟢 Groq LLM",
                "openai_llm": "🟢 OpenAI LLM",
                "gemini_llm": "🟢 Gemini LLM",
                "local_regex": "🟡 Local Regex",
            }
            st.markdown("**Extraction Mode**")
            st.markdown(f"**{mode_labels.get(mode, mode)}**")

        # Show degraded mode warning
        if diag.get("llm_extraction_mode") == "local_regex":
            st.warning(
                "⚠️ **Degraded Mode** — No LLM API key is configured. "
                "Extraction is using local regex-only fallback which may have lower accuracy. "
                "Set `GROQ_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` in your `.env` file for best results."
            )
        if diag.get("warnings"):
            with st.expander(f"⚠️ {len(diag['warnings'])} Warning(s)", expanded=False):
                for w in diag["warnings"]:
                    st.caption(f"• {w}")
    else:
        st.warning("Cannot reach API server — diagnostics unavailable.")

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# ============================
# Horizontal Navigation
# ============================

page = st.radio(
    "Navigation",
    [
        "📤 Upload Invoice",
        "📋 Extracted Data",
        "🛡️ Fraud Detection",
        "📊 Analytics",
        "🔬 Extraction Quality",
        "✅ Review Queue",
        "💬 AI Chat",
        "📈 System Metrics",
        "🔐 Security Ops",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

st.markdown("<br>", unsafe_allow_html=True)

# ============================
# PAGE 1: Upload Invoice
# ============================

if page == "📤 Upload Invoice":
    st.markdown('<h1 class="main-header">Upload Invoice</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload invoice documents for AI-powered extraction, classification, and fraud analysis</p>', unsafe_allow_html=True)

    upload_tab, bulk_tab, csv_tab = st.tabs(["📄 Single Upload", "📦 Bulk Upload", "📊 CSV Import"])

    # --- Single Upload ---
    with upload_tab:
        col1, col2 = st.columns([2, 1])

        with col1:
            uploaded_file = st.file_uploader(
                "Drop your invoice here",
                type=["png", "jpg", "jpeg", "pdf", "tiff", "bmp", "webp"],
                help="Supported formats: PNG, JPG, PDF, TIFF, BMP",
                key="single_upload",
            )

            if uploaded_file:
                if uploaded_file.type and uploaded_file.type.startswith("image/"):
                    st.image(uploaded_file, caption="Uploaded Invoice", width=500)
                else:
                    st.info(f"📄 Document uploaded: {uploaded_file.name}")

        with col2:
            st.markdown("### 🔧 Processing Options")
            ocr_backend = st.selectbox("OCR Engine", ["easyocr", "tesseract"], key="single_ocr_backend")
            extraction_mode = st.selectbox(
                "Extraction Model",
                ["auto", "groq", "gemini", "regex"],
                format_func=lambda x: {
                    "auto":   "🤖 Auto (Groq → Gemini → Regex)",
                    "groq":   "⚡ Groq (GPT-OSS 120B)",
                    "gemini": "✨ Gemini 3.6 Flash",
                    "regex":  "🔤 Regex Only (local, no LLM)",
                }[x],
                key="single_extraction_mode",
            )
            use_layoutlm = st.checkbox("Enable LayoutLM (Spatial Extraction)", value=False, help="Uses AI Document QA for higher accuracy but takes longer.")
            auto_classify = st.checkbox("Auto-classify expense", value=True)
            run_fraud = st.checkbox("Run fraud detection", value=True)

        if uploaded_file:
            if st.button("🚀 Process Invoice", type="primary", use_container_width=True, key="process_single"):
                with st.spinner("Processing invoice through AI pipeline..."):
                    progress = st.progress(0)
                    progress.progress(10, "📄 Uploading document...")
                    time.sleep(0.3)

                    result = api_call(
                        f"/api/upload?use_layoutlm={'true' if use_layoutlm else 'false'}&ocr_backend={ocr_backend}&extraction_mode={extraction_mode}",
                        method="POST",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")},
                    )

                    progress.progress(90, "✅ Processing complete!")
                    time.sleep(0.3)
                    progress.progress(100)

                if result and result.get("status") == "success":
                    st.cache_data.clear()

                    # Determine if multi-invoice response
                    if "invoices" in result and result.get("invoice_count", 1) > 1:
                        # Multi-invoice PDF
                        invoice_count = result["invoice_count"]
                        st.success(f"✅ {invoice_count} invoices detected and processed from this PDF!")
                        st.metric("Total Pages", result.get("page_count", 1))

                        for inv_idx, inv_result in enumerate(result["invoices"]):
                            extracted = inv_result.get("extracted_data", {})
                            fraud = inv_result.get("fraud_result", {})
                            inv_num = extracted.get("invoice_number", "N/A")
                            vendor = extracted.get("vendor_name", "N/A")
                            total = format_currency(extracted.get("total_amount"))

                            with st.expander(
                                f"📄 Invoice {inv_idx + 1}: {inv_num} — {vendor} — {total}",
                                expanded=(inv_idx == 0),
                            ):
                                c1, c2, c3 = st.columns(3)
                                with c1:
                                    st.metric("OCR Confidence", f"{inv_result.get('ocr_confidence', 0) * 100:.1f}%")
                                with c2:
                                    st.metric("Category", inv_result.get("expense_category", "N/A"))
                                with c3:
                                    st.metric("Fraud Score", f"{fraud.get('fraud_score', 0):.2f}")

                                col_a, col_b = st.columns(2)
                                with col_a:
                                    st.markdown(f"**Invoice Number:** {extracted.get('invoice_number', 'N/A')}")
                                    st.markdown(f"**Vendor:** {extracted.get('vendor_name', 'N/A')}")
                                    st.markdown(f"**Date:** {extracted.get('invoice_date', 'N/A')}")
                                    st.markdown(f"**GST Number:** {extracted.get('gst_number', 'N/A')}")
                                with col_b:
                                    st.markdown(f"**Total Amount:** {format_currency(extracted.get('total_amount'))}")
                                    st.markdown(f"**Subtotal:** {format_currency(extracted.get('subtotal'))}")
                                    st.markdown(f"**Tax Amount:** {format_currency(extracted.get('tax_amount'))}")
                                    st.markdown(f"**Processing Time:** {inv_result.get('processing_time_ms', 0)}ms")

                                if fraud.get("flags"):
                                    st.markdown("#### 🚩 Fraud Flags")
                                    for flag in fraud["flags"]:
                                        flag_icons = {
                                            "DUPLICATE": "🔁",
                                            "AMOUNT_MISMATCH": "⚠️",
                                            "SUSPICIOUS_VENDOR": "🏴",
                                            "INVALID_GST": "❌",
                                            "AUTOENCODER_ANOMALY": "🧠",
                                        }
                                        st.warning(f"{flag_icons.get(flag, '🚩')} {flag}")

                    else:
                        # Single invoice (backward compatible)
                        st.success("✅ Invoice processed successfully!")

                        # Results metrics
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("OCR Confidence", f"{result.get('ocr_confidence', 0) * 100:.1f}%")
                        with c2:
                            st.metric("Category", result.get("expense_category", "N/A"))
                        with c3:
                            fraud = result.get("fraud_result", {})
                            st.metric("Fraud Score", f"{fraud.get('fraud_score', 0):.2f}")
                        with c4:
                            st.metric("Pages", result.get("page_count", 1))

                        # Confidence visualization
                        st.markdown("### 🎯 Confidence Scores")
                        extracted = result.get("extracted_data", {})
                        field_conf = extracted.get("field_confidences", {})
                        if field_conf:
                            conf_html = ""
                            for field, conf_val in field_conf.items():
                                conf_html += confidence_bar(conf_val, field.replace("_", " ").title())
                            st.markdown(conf_html, unsafe_allow_html=True)

                        # Extracted data
                        st.markdown("### 📋 Extracted Fields")
                        col_a, col_b = st.columns(2)

                        with col_a:
                            st.markdown(f"**Invoice Number:** {extracted.get('invoice_number', 'N/A')}")
                            st.markdown(f"**Vendor:** {extracted.get('vendor_name', 'N/A')}")
                            st.markdown(f"**Date:** {extracted.get('invoice_date', 'N/A')}")
                            st.markdown(f"**GST Number:** {extracted.get('gst_number', 'N/A')}")

                        with col_b:
                            st.markdown(f"**Total Amount:** {format_currency(extracted.get('total_amount'))}")
                            st.markdown(f"**Subtotal:** {format_currency(extracted.get('subtotal'))}")
                            st.markdown(f"**Tax Amount:** {format_currency(extracted.get('tax_amount'))}")
                            st.markdown(f"**Processing Time:** {result.get('processing_time_ms', 0)}ms")

                        # Fraud flags
                        if fraud.get("flags"):
                            st.markdown("### 🚩 Fraud Flags")
                            for flag in fraud["flags"]:
                                flag_icons = {
                                    "DUPLICATE": "🔁",
                                    "AMOUNT_MISMATCH": "⚠️",
                                    "SUSPICIOUS_VENDOR": "🏴",
                                    "INVALID_GST": "❌",
                                    "AUTOENCODER_ANOMALY": "🧠",
                                }
                                st.warning(f"{flag_icons.get(flag, '🚩')} {flag}")

                    with st.expander("🔍 View Raw JSON Response"):
                        clean_res = {k: v for k, v in result.items() if k != "raw_text"}
                        st.json(clean_res)
                elif result:
                    st.error(f"Processing failed: {result}")

    # --- Bulk Upload ---
    with bulk_tab:
        st.markdown("### 📦 Bulk Invoice Upload")
        st.markdown("Upload multiple invoice files at once for batch processing.")
        
        use_layoutlm_bulk = st.checkbox("Enable LayoutLM (Spatial Extraction)", value=False, key="bulk_layoutlm_check")
        ocr_backend_bulk = st.selectbox("OCR Engine", ["easyocr", "tesseract"], key="bulk_ocr_backend")
        extraction_mode_bulk = st.selectbox(
            "Extraction Model",
            ["auto", "groq", "gemini", "regex"],
            format_func=lambda x: {
                "auto":   "🤖 Auto (Groq → Gemini → Regex)",
                "groq":   "⚡ Groq (GPT-OSS 120B)",
                "gemini": "✨ Gemini 3.6 Flash",
                "regex":  "🔤 Regex Only (local, no LLM)",
            }[x],
            key="bulk_extraction_mode",
        )

        bulk_files = st.file_uploader(
            "Select multiple invoice files",
            type=["png", "jpg", "jpeg", "pdf", "tiff", "bmp", "webp"],
            accept_multiple_files=True,
            key="bulk_upload",
        )

        if bulk_files:
            st.info(f"📁 {len(bulk_files)} file(s) selected")

            if st.button("🚀 Process All", type="primary", use_container_width=True, key="process_bulk"):
                progress = st.progress(0)
                results_container = st.container()

                files_list = []
                for f in bulk_files:
                    files_list.append(
                        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    )

                with st.spinner(f"Processing {len(bulk_files)} invoices..."):
                    try:
                        url = f"{API_BASE}/api/upload-bulk?use_layoutlm={'true' if use_layoutlm_bulk else 'false'}&ocr_backend={ocr_backend_bulk}&extraction_mode={extraction_mode_bulk}"
                        resp = HTTP.post(url, files=files_list, timeout=300)
                        resp.raise_for_status()
                        result = resp.json()
                    except Exception as e:
                        st.error(f"Bulk upload failed: {e}")
                        result = None

                progress.progress(100)

                if result:
                    st.cache_data.clear()
                    with results_container:
                        st.success(
                            f"✅ Processed: {result.get('processed', 0)} | "
                            f"❌ Failed: {result.get('failed', 0)}"
                        )

                        if result.get("results"):
                            df_results = pd.DataFrame([
                                {
                                    "File": r.get("file_name", "N/A"),
                                    "Invoice #": r.get("extracted_data", {}).get("invoice_number", "N/A"),
                                    "Vendor": r.get("extracted_data", {}).get("vendor_name", "N/A"),
                                    "Amount": format_currency(r.get("extracted_data", {}).get("total_amount")),
                                    "Category": r.get("expense_category", "N/A"),
                                    "Fraud Score": r.get("fraud_result", {}).get("fraud_score", 0),
                                    "OCR Conf": f"{r.get('ocr_confidence', 0)*100:.1f}%",
                                }
                                for r in result["results"]
                            ])
                            st.dataframe(df_results, use_container_width=True, hide_index=True)

                        if result.get("errors"):
                            st.error("Failed files:")
                            for err in result["errors"]:
                                st.markdown(f"- **{err['file']}**: {err['error']}")

    # --- CSV Import ---
    with csv_tab:
        st.markdown("### 📊 Import from CSV Dataset")
        st.markdown(
            "Upload a CSV file with invoice data. Expected columns: "
            "`vendor_name`, `invoice_number`, `invoice_date`, `total_amount`, "
            "`subtotal`, `tax_amount`, `gst_number`, `expense_category`"
        )

        csv_file = st.file_uploader(
            "Select CSV file",
            type=["csv"],
            key="csv_upload",
        )

        if csv_file:
            # Preview
            try:
                preview_df = pd.read_csv(io.BytesIO(csv_file.getvalue()), nrows=5)
                st.markdown("**Preview (first 5 rows):**")
                st.dataframe(preview_df, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Cannot read CSV: {e}")

            if st.button("📥 Import CSV", type="primary", use_container_width=True, key="import_csv"):
                with st.spinner("Importing CSV data..."):
                    result = api_call(
                        "/api/upload-csv",
                        method="POST",
                        files={"file": (csv_file.name, csv_file.getvalue(), "text/csv")},
                    )

                if result and result.get("status") == "success":
                    st.cache_data.clear()
                    st.success(f"✅ Imported {result.get('imported', 0)} invoices from {csv_file.name}")
                elif result:
                    st.error(f"Import failed: {result}")


# ============================
# PAGE 2: Extracted Data View
# ============================

elif page == "📋 Extracted Data":
    st.markdown('<h1 class="main-header">Extracted Invoice Data</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">View and manage all processed invoices</p>', unsafe_allow_html=True)

    # Filters
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        vendor_filter = st.text_input("🔍 Filter by vendor", "")
    with col2:
        min_amt = st.number_input("Min Amount (₹)", min_value=0.0, value=0.0, step=1000.0)
    with col3:
        max_amt = st.number_input("Max Amount (₹)", min_value=0.0, value=0.0, step=1000.0)
    with col4:
        cat_filter = st.selectbox("Category", ["All"] + [
            "Travel", "Food & Dining", "Office Supplies", "Utilities",
            "Software & Subscriptions", "Professional Services",
            "Marketing", "Maintenance", "Telecommunications", "Miscellaneous",
        ])

    # Fetch data
    params = {}
    if vendor_filter:
        params["vendor"] = vendor_filter
    if min_amt > 0:
        params["min_amount"] = min_amt
    if max_amt > 0:
        params["max_amount"] = max_amt
    if cat_filter != "All":
        params["category"] = cat_filter

    data = cached_api_get("/api/invoices", params=tuple(sorted(params.items())))

    if data and data.get("invoices"):
        invoices = data["invoices"]
        st.markdown(f"### 📑 {len(invoices)} Invoice(s) Found")

        # Convert to DataFrame for display
        df = pd.DataFrame(invoices)
        display_cols = [
            "id", "invoice_number", "vendor_name", "invoice_date",
            "total_amount", "expense_category", "ocr_confidence", "source_type",
        ]
        available_cols = [c for c in display_cols if c in df.columns]

        if available_cols:
            display_df = df[available_cols].copy()
            if "total_amount" in display_df.columns:
                display_df["total_amount"] = display_df["total_amount"].apply(
                    lambda x: format_currency(x) if x else "N/A"
                )
            if "ocr_confidence" in display_df.columns:
                display_df["ocr_confidence"] = display_df["ocr_confidence"].apply(
                    lambda x: f"{x*100:.1f}%" if x else "N/A"
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "id": st.column_config.NumberColumn("ID", width=60),
                    "invoice_number": st.column_config.TextColumn("Invoice #"),
                    "vendor_name": st.column_config.TextColumn("Vendor"),
                    "invoice_date": st.column_config.TextColumn("Date"),
                    "total_amount": st.column_config.TextColumn("Amount"),
                    "expense_category": st.column_config.TextColumn("Category"),
                    "ocr_confidence": st.column_config.TextColumn("OCR Conf"),
                    "source_type": st.column_config.TextColumn("Source"),
                },
            )

        # Detail view
        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 📄 Invoice Detail")

        inv_ids = [str(inv["id"]) for inv in invoices]
        selected_id = st.selectbox("Select Invoice ID", inv_ids)

        if selected_id:
            inv_detail = api_call(f"/api/invoices/{selected_id}")
            if inv_detail:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Invoice #", inv_detail.get("invoice_number", "N/A"))
                with c2:
                    st.metric("Total", format_currency(inv_detail.get("total_amount")))
                with c3:
                    st.metric("Category", inv_detail.get("expense_category", "N/A"))
                with c4:
                    fr = inv_detail.get("fraud_result")
                    if fr:
                        st.metric("Fraud Score", f"{fr.get('fraud_score', 0):.2f}")

                # Confidence visualization for this invoice
                if inv_detail.get("extracted_json") and inv_detail["extracted_json"].get("field_confidences"):
                    st.markdown("#### 🎯 Field Extraction Confidence")
                    conf_html = ""
                    for field, conf_val in inv_detail["extracted_json"]["field_confidences"].items():
                        conf_html += confidence_bar(conf_val, field.replace("_", " ").title())
                    st.markdown(conf_html, unsafe_allow_html=True)

                with st.expander("📝 Full Extracted Data"):
                    clean_detail = {k: v for k, v in inv_detail.items() if k != "raw_text"}
                    st.json(clean_detail)
    else:
        st.info("No invoices found. Upload invoices to get started! 📤")


# ============================
# PAGE 3: Fraud Detection Dashboard
# ============================

elif page == "🛡️ Fraud Detection":
    st.markdown('<h1 class="main-header">Fraud Detection Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered fraud analysis with multi-signal detection</p>', unsafe_allow_html=True)

    analytics = cached_api_get("/api/analytics")

    if analytics:
        summary = analytics.get("summary", {})
        flagged = analytics.get("flagged", [])

        # Overview metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Total Invoices", summary.get("total_invoices", 0))
        with c2:
            st.metric(
                "🚩 Flagged",
                summary.get("flagged_count", 0),
                delta=f"{summary.get('flagged_count', 0)} need review" if summary.get("flagged_count", 0) > 0 else None,
                delta_color="inverse",
            )
        with c3:
            st.metric("🔴 High Risk", summary.get("high_risk_count", 0))
        with c4:
            total = summary.get("total_invoices", 1) or 1
            fraud_rate = summary.get("flagged_count", 0) / total * 100
            st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
        with c5:
            avg_conf = summary.get("avg_ocr_confidence", 0)
            st.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        if flagged:
            col1, col2 = st.columns([1, 1])

            # Fraud Score Distribution
            with col1:
                st.markdown("### 📊 Fraud Score Distribution")
                fraud_scores = [f.get("fraud", {}).get("fraud_score", 0) for f in flagged]
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=fraud_scores,
                    nbinsx=20,
                    marker=dict(
                        color=fraud_scores,
                        colorscale=[[0, "#2ed573"], [0.5, "#ffa502"], [1, "#ff4757"]],
                    ),
                ))
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Fraud Score",
                    yaxis_title="Count",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

            # Fraud Type Breakdown
            with col2:
                st.markdown("### 🎯 Fraud Signal Breakdown")
                flag_types = {
                    "Duplicate": 0, "Amount Mismatch": 0,
                    "Suspicious Vendor": 0, "Invalid GST": 0,
                    "Autoencoder Anomaly": 0,
                }
                for f in flagged:
                    fraud_data = f.get("fraud", {})
                    if fraud_data.get("is_duplicate"):
                        flag_types["Duplicate"] += 1
                    if fraud_data.get("has_amount_mismatch"):
                        flag_types["Amount Mismatch"] += 1
                    if fraud_data.get("is_suspicious_vendor"):
                        flag_types["Suspicious Vendor"] += 1
                    ae_score = fraud_data.get("autoencoder_score", 0)
                    if ae_score and ae_score > 0.5:
                        flag_types["Autoencoder Anomaly"] += 1

                fig2 = go.Figure(data=[go.Pie(
                    labels=list(flag_types.keys()),
                    values=list(flag_types.values()),
                    hole=0.5,
                    marker=dict(colors=["#ff6b81", "#ffa502", "#a29bfe", "#fd79a8", "#00cec9"]),
                )])
                fig2.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                    showlegend=True,
                )
                st.plotly_chart(fig2, use_container_width=True)

            # Multi-signal radar chart for top flagged invoice
            if flagged:
                st.markdown("### 🕸️ Top Flagged Invoice — Signal Radar")
                top = flagged[0].get("fraud", {})
                radar_fig = go.Figure()
                radar_fig.add_trace(go.Scatterpolar(
                    r=[
                        top.get("duplicate_score", 0),
                        top.get("gst_validity_score", 0),
                        top.get("amount_mismatch_score", 0),
                        top.get("vendor_anomaly_score", 0),
                        top.get("autoencoder_score", 0),
                    ],
                    theta=["Duplicate", "GST Invalid", "Amount Mismatch", "Vendor Anomaly", "Autoencoder"],
                    fill="toself",
                    name=f"Invoice #{flagged[0].get('invoice_number', 'N/A')}",
                    line=dict(color="#ff6b81"),
                    fillcolor="rgba(255, 107, 129, 0.2)",
                ))
                radar_fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=400,
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1]),
                        bgcolor="rgba(0,0,0,0)",
                    ),
                    margin=dict(l=40, r=40, t=40, b=40),
                )
                st.plotly_chart(radar_fig, use_container_width=True)

            # Flagged Invoices List
            st.markdown("### 🚩 Flagged Invoices")

            for inv in flagged:
                fraud_data = inv.get("fraud", {})
                score = fraud_data.get("fraud_score", 0)
                risk_class = "fraud-high" if score >= 0.7 else ("fraud-medium" if score >= 0.4 else "fraud-low")

                st.markdown(f"""
                <div class="invoice-card {risk_class}">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <strong style="font-size:1.1rem;">Invoice #{inv.get('invoice_number', 'N/A')}</strong>
                            <span style="color:#9999cc; margin-left:12px;">{inv.get('vendor_name', 'Unknown')}</span>
                        </div>
                        <div>
                            {get_risk_badge(score)}
                            <span style="font-weight:700; margin-left:8px; font-size:1.2rem;">
                                {score:.2f}
                            </span>
                        </div>
                    </div>
                    <div style="margin-top:10px; color:#9999cc;">
                        Amount: {format_currency(inv.get('total_amount'))} |
                        Date: {inv.get('invoice_date', 'N/A')} |
                        Notes: {fraud_data.get('notes', 'No notes')}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                inv_db_id = inv.get("id")
                if inv_db_id is not None:
                    cur_gt = ((inv.get("extracted_json") or {}).get("ground_truth") or {}).get("is_fraud")
                    lbl_text = (
                        "🚨 Labelled: Fraud" if cur_gt is True
                        else ("✅ Labelled: Clean" if cur_gt is False else "Unlabelled")
                    )
                    bc1, bc2, bc3 = st.columns([2, 1, 1])
                    with bc1:
                        st.caption(f"Ground truth label: **{lbl_text}**")
                    with bc2:
                        if st.button("✅ Mark Clean", key=f"lbl_clean_{inv_db_id}", use_container_width=True):
                            res = api_call(f"/api/invoices/{inv_db_id}/label", method="PATCH", json={"is_fraud": False})
                            if res:
                                st.cache_data.clear()
                                st.success(f"Invoice #{inv_db_id} marked Clean.")
                                st.rerun()
                    with bc3:
                        if st.button("🚨 Mark Fraud", key=f"lbl_fraud_{inv_db_id}", use_container_width=True):
                            res = api_call(f"/api/invoices/{inv_db_id}/label", method="PATCH", json={"is_fraud": True})
                            if res:
                                st.cache_data.clear()
                                st.warning(f"Invoice #{inv_db_id} marked Fraud.")
                                st.rerun()
        else:
            st.success("✅ No flagged invoices! All invoices appear clean.")

        # Quick labeler for ANY invoice (including unflagged ones so live Precision/Recall/F1 work)
        inv_resp = cached_api_get("/api/invoices")
        all_invoices = (inv_resp or {}).get("invoices", [])
        if all_invoices:
            with st.expander("🏷️ Label Any Invoice for Live Fraud Evaluation"):
                st.caption("Adding Clean/Fraud labels switches **System Metrics → Fraud Evaluation** from synthetic benchmarks to your real data.")
                options = {
                    f"ID {inv['id']} — {inv.get('invoice_number') or 'N/A'} | {inv.get('vendor_name') or 'Unknown'} | {format_currency(inv.get('total_amount'))}": inv["id"]
                    for inv in all_invoices
                }
                chosen = st.selectbox("Select Invoice", list(options.keys()), key="label_any_select")
                chosen_id = options[chosen]
                note_val = st.text_input("Optional note", key="label_any_note")
                lc1, lc2 = st.columns(2)
                with lc1:
                    if st.button("✅ Save as Clean", key="label_any_clean", use_container_width=True):
                        if api_call(f"/api/invoices/{chosen_id}/label", method="PATCH", json={"is_fraud": False, "notes": note_val}):
                            st.cache_data.clear()
                            st.success(f"Invoice ID {chosen_id} labelled Clean.")
                            st.rerun()
                with lc2:
                    if st.button("🚨 Save as Fraud", key="label_any_fraud", use_container_width=True):
                        if api_call(f"/api/invoices/{chosen_id}/label", method="PATCH", json={"is_fraud": True, "notes": note_val}):
                            st.cache_data.clear()
                            st.warning(f"Invoice ID {chosen_id} labelled Fraud.")
                            st.rerun()
    else:
        st.info("No data available. Upload invoices to see fraud analysis.")


# ============================
# PAGE 4: Analytics Dashboard
# ============================

elif page == "📊 Analytics":
    st.markdown('<h1 class="main-header">Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comprehensive spending insights, trends, and vendor clustering</p>', unsafe_allow_html=True)

    analytics = cached_api_get("/api/analytics")

    if analytics:
        summary = analytics.get("summary", {})

        # Key Metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("💰 Total Spending", format_currency(summary.get("total_amount", 0)))
        with c2:
            st.metric("📄 Total Invoices", summary.get("total_invoices", 0))
        with c3:
            st.metric("📊 Avg Invoice", format_currency(summary.get("average_amount", 0)))
        with c4:
            st.metric("⚠️ Flagged", summary.get("flagged_count", 0))

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Charts Row 1
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📂 Spending by Category")
            cat_data = analytics.get("by_category", [])
            if cat_data:
                df_cat = pd.DataFrame(cat_data)
                fig = px.bar(
                    df_cat, x="category", y="total",
                    color="total",
                    color_continuous_scale=["#667eea", "#764ba2", "#f093fb"],
                    text="count",
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="", yaxis_title="Amount (₹)",
                    height=400,
                    showlegend=False,
                    margin=dict(l=20, r=20, t=10, b=20),
                )
                fig.update_traces(texttemplate="%{text} invoices", textposition="outside")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No category data available.")

        with col2:
            st.markdown("### 🏢 Top Vendors")
            vendor_data = analytics.get("by_vendor", [])
            if vendor_data:
                df_vendor = pd.DataFrame(vendor_data)
                fig2 = px.bar(
                    df_vendor, y="vendor", x="total",
                    orientation="h",
                    color="total",
                    color_continuous_scale=["#2ed573", "#ffa502", "#ff4757"],
                )
                fig2.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Amount (₹)", yaxis_title="",
                    height=400,
                    showlegend=False,
                    margin=dict(l=20, r=20, t=10, b=20),
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No vendor data available.")

        # Charts Row 2
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("### 📈 Monthly Spending Trend")
            monthly = analytics.get("monthly", [])
            if monthly:
                df_monthly = pd.DataFrame(monthly)
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(
                    x=df_monthly["month"],
                    y=df_monthly["total"],
                    mode="lines+markers",
                    line=dict(color="#667eea", width=3),
                    marker=dict(size=10, color="#764ba2"),
                    fill="tozeroy",
                    fillcolor="rgba(102, 126, 234, 0.1)",
                ))
                fig3.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Month", yaxis_title="Amount (₹)",
                    height=400,
                    margin=dict(l=20, r=20, t=10, b=20),
                )
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("No monthly data available.")

        with col4:
            st.markdown("### 🍩 Category Distribution")
            if cat_data:
                df_cat = pd.DataFrame(cat_data)
                fig4 = go.Figure(data=[go.Pie(
                    labels=df_cat["category"],
                    values=df_cat["total"],
                    hole=0.45,
                    marker=dict(colors=px.colors.qualitative.Set3),
                )])
                fig4.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=400,
                    margin=dict(l=20, r=20, t=10, b=20),
                )
                st.plotly_chart(fig4, use_container_width=True)
            else:
                st.info("No category distribution data.")

        # Vendor Clustering
        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🏷️ Vendor Clustering Analysis")

        if st.button("🔄 Run Vendor Clustering", use_container_width=False, key="run_clustering"):
            with st.spinner("Clustering vendors..."):
                cluster_data = api_call("/api/vendor-clusters")

            if cluster_data and not cluster_data.get("error"):
                cluster_summary = cluster_data.get("summary", {})
                clusters = cluster_data.get("clusters", [])
                outliers = cluster_data.get("outliers", [])

                cc1, cc2, cc3 = st.columns(3)
                with cc1:
                    st.metric("Total Vendors", cluster_summary.get("total_vendors", 0))
                with cc2:
                    st.metric("Clusters Found", cluster_summary.get("dbscan_clusters", 0))
                with cc3:
                    st.metric("🚩 Outliers", cluster_summary.get("dbscan_outliers", 0))

                if clusters:
                    cluster_df = pd.DataFrame([
                        {
                            "Cluster": c["cluster_name"],
                            "Vendors": c["vendor_count"],
                            "Avg Amount": format_currency(c["avg_amount"]),
                            "Total Spending": format_currency(c["total_spending"]),
                        }
                        for c in clusters
                    ])
                    st.dataframe(cluster_df, use_container_width=True, hide_index=True)

                if outliers:
                    st.warning(f"🚩 {len(outliers)} outlier vendor(s) detected:")
                    for o in outliers:
                        st.markdown(
                            f"- **{o['vendor']}** — "
                            f"Avg: {format_currency(o['features']['avg_amount'])}, "
                            f"Invoices: {o['features']['invoice_count']}"
                        )
            elif cluster_data:
                st.info(cluster_data.get("error", "Insufficient data for clustering."))

    else:
        st.info("No analytics data. Upload invoices to see insights! 📤")


# ============================
# PAGE 5: Extraction Quality Heatmap
# ============================

elif page == "🔬 Extraction Quality":
    st.markdown('<h1 class="main-header">Extraction Quality</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Confidence heatmap across invoices and fields</p>', unsafe_allow_html=True)

    data = cached_api_get("/api/invoices")

    if data and data.get("invoices"):
        invoices = data["invoices"]

        fields = ["invoice_number", "invoice_date", "vendor_name", "total", "gstin", "amount_consistency"]
        z = []
        labels = []

        for inv in invoices[:50]:  # limit to 50 for performance
            conf = {}
            ext_json = inv.get("extracted_json") or {}
            if isinstance(ext_json, dict):
                conf = ext_json.get("field_confidences", {})

            z.append([conf.get(f, 0) for f in fields])
            labels.append(inv.get("invoice_number") or f"ID-{inv['id']}")

        if z:
            fig = go.Figure(data=go.Heatmap(
                z=z,
                x=[f.replace("_", " ").title() for f in fields],
                y=labels,
                colorscale="RdYlGn",
                zmin=0,
                zmax=1,
                text=z,
                texttemplate="%{text:.0%}",
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                title="Extraction Confidence per Invoice × Field",
                height=max(400, len(labels) * 30),
                margin=dict(l=20, r=20, t=50, b=20),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Summary stats
            st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
            st.markdown("### 📊 Quality Summary")

            z_arr = [[c for c in row] for row in z]
            flat = [c for row in z_arr for c in row]
            if flat:
                avg_conf = sum(flat) / len(flat)
                low_count = sum(1 for c in flat if c < 0.5)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Avg Field Confidence", f"{avg_conf*100:.1f}%")
                with c2:
                    st.metric("Low Confidence Fields", low_count)
                with c3:
                    needs_review = sum(1 for inv in invoices if (inv.get("confidence_score") or 0) < 0.7)
                    st.metric("Invoices Needing Review", needs_review)
        else:
            st.info("No confidence data available yet.")
    else:
        st.info("No invoices found. Upload invoices to see extraction quality! 📤")


# ============================
# PAGE 6: Human Review Queue
# ============================

elif page == "✅ Review Queue":
    st.markdown('<h1 class="main-header">Human Review Queue</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Review and correct invoices with low extraction confidence</p>', unsafe_allow_html=True)

    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.7, 0.05)
    review_data = api_call(f"/api/invoices/review-queue?threshold={threshold}")

    if review_data and review_data.get("invoices"):
        invoices = review_data["invoices"]
        st.warning(f"⚠️ {len(invoices)} invoice(s) need review (confidence < {threshold*100:.0f}%)")

        for inv in invoices[:20]:
            with st.expander(
                f"📄 Invoice #{inv.get('invoice_number', 'N/A')} — "
                f"{inv.get('vendor_name', 'Unknown')} — "
                f"Confidence: {(inv.get('confidence_score') or 0)*100:.0f}%"
            ):
                col_view, col_edit = st.columns(2)

                with col_view:
                    st.markdown("**Current Extracted Data:**")
                    st.markdown(f"- **Invoice #:** {inv.get('invoice_number', 'N/A')}")
                    st.markdown(f"- **Vendor:** {inv.get('vendor_name', 'N/A')}")
                    st.markdown(f"- **Date:** {inv.get('invoice_date', 'N/A')}")
                    st.markdown(f"- **GST:** {inv.get('gst_number', 'N/A')}")
                    st.markdown(f"- **Total:** {format_currency(inv.get('total_amount'))}")
                    st.markdown(f"- **Category:** {inv.get('expense_category', 'N/A')}")

                with col_edit:
                    st.markdown("**Corrections:**")
                    inv_id = inv["id"]
                    new_inv_num = st.text_input("Invoice Number", value=inv.get("invoice_number", "") or "", key=f"inv_num_{inv_id}")
                    new_vendor = st.text_input("Vendor Name", value=inv.get("vendor_name", "") or "", key=f"vendor_{inv_id}")
                    new_date = st.text_input("Invoice Date (YYYY-MM-DD)", value=inv.get("invoice_date", "") or "", key=f"date_{inv_id}")
                    new_total = st.text_input("Total Amount", value=str(inv.get("total_amount", "") or ""), key=f"total_{inv_id}")

                    if st.button("✅ Submit Corrections", key=f"correct_{inv_id}"):
                        corrections = {}
                        if new_inv_num:
                            corrections["invoice_number"] = new_inv_num
                        if new_vendor:
                            corrections["vendor_name"] = new_vendor
                        if new_date:
                            corrections["invoice_date"] = new_date
                        if new_total:
                            try:
                                corrections["total_amount"] = float(new_total.replace(",", ""))
                            except ValueError:
                                pass

                        if corrections:
                            result = api_call(
                                f"/api/invoices/{inv_id}/correct",
                                method="PATCH",
                                json={"corrections": corrections},
                            )
                            if result and result.get("status") == "updated":
                                st.success(f"✅ Invoice #{inv_id} corrected!")
                                st.cache_data.clear()
                                time.sleep(0.5)
                                st.rerun()
                            else:
                                st.error("Correction failed.")
                        else:
                            st.warning("No changes to submit.")
    elif review_data:
        st.success("✅ All invoices pass the confidence threshold! No review needed.")
    else:
        st.info("No data available. Upload invoices to get started.")


# ============================
# PAGE 7: AI Chat Interface (RAG)
# ============================

elif page == "💬 AI Chat":
    st.markdown('<h1 class="main-header">AI Financial Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions about your invoices using natural language</p>', unsafe_allow_html=True)

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "👋 Hello! I'm your AI financial assistant. I can help you "
                    "analyze your invoices. Try asking me:\n\n"
                    "- *\"Show invoices above ₹50,000\"*\n"
                    "- *\"Which vendor billed the most?\"*\n"
                    "- *\"Find suspicious invoices\"*\n"
                    "- *\"What's the total spending?\"*\n"
                    "- *\"Show monthly spending trends\"*"
                ),
            }
        ]

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_input = st.chat_input("Ask about your invoices...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Analyzing..."):
                result = api_call(
                    "/api/query",
                    method="POST",
                    json={"query": user_input, "top_k": 5},
                )

            if result:
                answer = result.get("answer", "I couldn't process that query.")
                st.markdown(answer)

                sources = result.get("sources", [])
                if sources:
                    with st.expander(f"📎 Sources ({len(sources)} invoices)"):
                        for src in sources:
                            st.markdown(
                                f"- Invoice #{src['invoice_id']} "
                                f"(relevance: {src['relevance']:.2f})"
                            )

                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )
            else:
                error_msg = "❌ Sorry, I couldn't process that request. Please make sure the API server is running."
                st.markdown(error_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": error_msg}
                )

    # Suggested queries
    st.markdown("---")
    st.markdown("### 💡 Suggested Queries")

    suggestions = [
        "What's the total spending?",
        "Which vendor billed the most?",
        "Show invoices above ₹50,000",
        "Find suspicious invoices",
        "Show spending by category",
    ]

    cols = st.columns(len(suggestions))
    for col, suggestion in zip(cols, suggestions):
        with col:
            if st.button(suggestion, use_container_width=True, key=f"suggest_{suggestion}"):
                st.session_state.chat_history.append(
                    {"role": "user", "content": suggestion}
                )
                result = api_call(
                    "/api/query",
                    method="POST",
                    json={"query": suggestion, "top_k": 5},
                )
                if result:
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": result.get("answer", "")}
                    )
                st.rerun()


# ============================
# PAGE 6: System Metrics
# ============================

elif page == "📈 System Metrics":
    st.markdown('<h1 class="main-header">System Performance Metrics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Monitor extraction accuracy, fraud detection precision, and system health</p>', unsafe_allow_html=True)

    metrics = cached_api_get("/api/metrics")
    evaluation = cached_api_get("/api/evaluation")

    if metrics:
        # Overview
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("📄 Total Processed", metrics.get("total_processed", 0))
        with c2:
            st.metric("🎯 Avg OCR Confidence", f"{metrics.get('avg_ocr_confidence', 0):.1f}%")
        with c3:
            st.metric("⚡ Avg Processing Time", f"{metrics.get('avg_processing_time_ms', 0):.0f}ms")

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Field Extraction Rates
        st.markdown("### 📋 Field Extraction Success Rates")
        field_rates = metrics.get("field_extraction_rates", {})
        if field_rates:
            # Gauge chart
            fig_gauge = go.Figure()
            fields = list(field_rates.keys())
            values = list(field_rates.values())
            colors = ["#667eea", "#764ba2", "#f093fb", "#2ed573", "#ffa502"]

            for i, (field, val) in enumerate(zip(fields, values)):
                fig_gauge.add_trace(go.Bar(
                    x=[val],
                    y=[field.replace("_", " ").title()],
                    orientation="h",
                    marker=dict(
                        color=colors[i % len(colors)],
                        line=dict(width=0),
                    ),
                    text=[f"{val:.1f}%"],
                    textposition="inside",
                    name=field,
                    showlegend=False,
                ))

            fig_gauge.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Success Rate (%)", range=[0, 100]),
                yaxis=dict(title=""),
                height=300,
                margin=dict(l=20, r=20, t=10, b=20),
                barmode="group",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Target indicators
            st.markdown("#### 🎯 Performance vs Targets")
            target_cols = st.columns(5)
            targets = {
                "invoice_number": 95,
                "vendor_name": 95,
                "total_amount": 95,
                "invoice_date": 90,
                "gst_number": 90,
            }
            for col, (field, target) in zip(target_cols, targets.items()):
                actual = field_rates.get(field, 0)
                with col:
                    delta = actual - target
                    st.metric(
                        field.replace("_", " ").title(),
                        f"{actual:.1f}%",
                        delta=f"{delta:+.1f}%",
                        delta_color="normal" if delta >= 0 else "inverse",
                    )

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Fraud Detection Stats
        st.markdown("### 🛡️ Fraud Detection Statistics")
        fraud_stats = metrics.get("fraud_detection", {})
        fraud_eval = (evaluation or {}).get("fraud", {})
        if fraud_stats:
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.metric("Total Checked", fraud_stats.get("total_checked", 0))
            with fc2:
                st.metric("Flagged", fraud_stats.get("flagged", 0))
            with fc3:
                st.metric("Flag Rate", f"{fraud_stats.get('flag_rate', 0):.1f}%")

        st.markdown("#### 📏 Fraud Evaluation (Labelled Data)")
        benchmark_fraud = (evaluation or {}).get("benchmark_fraud") or {}
        live_labelled = fraud_eval.get("labelled_samples", 0)
        if live_labelled > 0:
            ec1, ec2, ec3, ec4 = st.columns(4)
            with ec1:
                st.metric("Labelled Samples", live_labelled)
            with ec2:
                p = fraud_eval.get("precision")
                st.metric("Precision", f"{p * 100:.1f}%" if p is not None else "N/A")
            with ec3:
                r = fraud_eval.get("recall")
                st.metric("Recall", f"{r * 100:.1f}%" if r is not None else "N/A")
            with ec4:
                f1 = fraud_eval.get("f1")
                st.metric("F1 Score", f"{f1 * 100:.1f}%" if f1 is not None else "N/A")
        elif benchmark_fraud:
            st.caption(
                f"No live uploaded invoices carry `ground_truth.is_fraud` labels yet — "
                f"showing measured **SYNTHETIC** benchmark results from `{benchmark_fraud.get('source_file', 'results/fraud_eval.json')}` "
                f"(MEDIUM threshold {benchmark_fraud.get('threshold', 0.4)})."
            )
            ec1, ec2, ec3, ec4 = st.columns(4)
            with ec1:
                st.metric("Labelled Samples (Synthetic)", benchmark_fraud.get("dataset_size", 0))
            with ec2:
                p = benchmark_fraud.get("precision")
                st.metric("Precision", f"{p * 100:.1f}%" if p is not None else "N/A")
            with ec3:
                r = benchmark_fraud.get("recall")
                st.metric("Recall", f"{r * 100:.1f}%" if r is not None else "N/A")
            with ec4:
                f1 = benchmark_fraud.get("f1")
                st.metric("F1 Score", f"{f1 * 100:.1f}%" if f1 is not None else "N/A")
            extra_parts = []
            if benchmark_fraud.get("pr_auc") is not None:
                extra_parts.append(f"PR-AUC: {benchmark_fraud['pr_auc'] * 100:.1f}%")
            if benchmark_fraud.get("roc_auc") is not None:
                extra_parts.append(f"ROC-AUC: {benchmark_fraud['roc_auc'] * 100:.1f}%")
            if benchmark_fraud.get("fpr") is not None:
                extra_parts.append(f"FPR: {benchmark_fraud['fpr'] * 100:.2f}%")
            if extra_parts:
                st.caption(" · ".join(extra_parts))
        else:
            ec1, ec2, ec3, ec4 = st.columns(4)
            with ec1:
                st.metric("Labelled Samples", 0)
            with ec2:
                st.metric("Precision", "N/A")
            with ec3:
                st.metric("Recall", "N/A")
            with ec4:
                st.metric("F1 Score", "N/A")
            st.caption("No labelled invoices in DB and no `results/fraud_eval.json` benchmark file found.")

        # Confidence breakdown
        st.markdown("### 🎯 Overall Confidence Summary")
        conf_html = ""
        overall_conf = metrics.get("avg_ocr_confidence", 0) / 100
        conf_html += confidence_bar(overall_conf, "OCR Extraction")

        # Field extraction fill-rate from evaluation endpoint
        extraction_eval = (evaluation or {}).get("extraction", {})
        fill_rate = extraction_eval.get("field_fill_rate")
        if fill_rate is not None:
            conf_html += confidence_bar(fill_rate, "Field Extraction Fill Rate")
        elif field_rates:
            avg_extraction = sum(field_rates.values()) / len(field_rates) / 100
            conf_html += confidence_bar(avg_extraction, "Field Extraction")

        if fraud_eval.get("precision") is not None:
            conf_html += confidence_bar(float(fraud_eval["precision"]), "Fraud Precision")
        elif fraud_stats.get("total_checked", 0) > 0:
            precision_approx = min(1.0, 1 - fraud_stats.get("flag_rate", 0) / 100 * 0.5)
            conf_html += confidence_bar(precision_approx, "Fraud Detection Precision")

        st.markdown(conf_html, unsafe_allow_html=True)

        if evaluation:
            st.markdown("#### 🧪 Evaluation Snapshot")
            extraction_eval = evaluation.get("extraction", {})
            eval_note = (
                f"Evaluated {extraction_eval.get('evaluated_invoices', 0)} invoices. "
                f"Field fill rate: {((extraction_eval.get('field_fill_rate') or 0) * 100):.1f}%."
            )
            st.caption(eval_note)

    else:
        st.info("No metrics available. Process some invoices first to see performance data.")

elif page == "🔐 Security Ops":
    from frontend.soc_dashboard import render_soc_dashboard
    render_soc_dashboard(api_call)
