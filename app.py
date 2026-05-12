"""
app.py — Streamlit web interface for the Disaster Damage Report Generator.
Improvements:
  - Vision auto-fills ALL fields (no manual entry required)
  - Vision model selector: Auto (OpenCV heuristics) / seg_best_improved.pth / seg_best.pth
  - Disaster background imagery in header
  - Insurance-style PDF-ready report rendering
  - Location auto-extracted from image filename / EXIF where possible
"""

import os
import re
import streamlit as st
from pathlib import Path

from model import generate_report, check_ollama_running, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, save_report, extract_severity, extract_reoccupancy
from vision import analyze_image_bytes

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disaster Damage Report Generator",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Disaster stock background URLs (Unsplash – royalty free) ───────────────
DISASTER_BG = {
    "Flood":       "https://images.unsplash.com/photo-1547683905-f686c993aae5?w=1600&q=80",
    "Hurricane":   "https://images.unsplash.com/photo-1604595967735-b408809f4ab8?w=1600&q=80",
    "Earthquake":  "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=1600&q=80",
    "Wildfire":    "https://images.unsplash.com/photo-1473073899705-e7b1055a7419?w=1600&q=80",
    "Tornado":     "https://images.unsplash.com/photo-1504608524841-42584120d194?w=1600&q=80",
    "Tsunami":     "https://images.unsplash.com/photo-1559827260-dc66d52bef19?w=1600&q=80",
    "Other":       "https://images.unsplash.com/photo-1578662996442-48f60103fc96?w=1600&q=80",
}

# ── Available segmentation models ─────────────────────────────────────────
SEG_MODELS = {
    "Auto (OpenCV heuristics)":                        None,
    "Efficient Net +U Net  (seg_best_improved.pth)":    "seg_best_improved.pth",
    #"DeepLabV3+ Best  (seg_best.pth)":                 "seg_best.pth",
}

DISASTER_OPTIONS = ["Flood","Hurricane","Earthquake","Wildfire","Tornado","Tsunami","Other"]
BUILDING_OPTIONS = [
    "Residential (Single-family)","Residential (Multi-family)",
    "Commercial","Industrial","Government / Public","Mixed-use",
]
DAMAGE_OPTIONS = ["Minor","Moderate","Major","Catastrophic"]

# ── Theme CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=Syne:wght@400;700;800&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --bg0:#f0f4f8;--bg1:#0c1420;--bg2:#e8eef5;--bg3:#dde6f0;--bg4:#cdd9e8;
    --teal:#007a65;--teal-dim:#005a4a;--teal-bright:#00c9a7;--cyan:#0284c7;--amber:#d97706;
    --rose:#e11d48;--green:#059669;--slate:#475569;--light:#1e293b;
    --border:#b0c4d8;--border2:#8aa8c4;
    --mono:'IBM Plex Mono',monospace;--display:'Syne',sans-serif;--body:'Inter',sans-serif;
    --glow-t:0 0 24px rgba(0,122,101,0.20);--glow-r:0 0 24px rgba(225,29,72,0.20);
}
html,body,[class*="css"]{background-color:var(--bg0)!important;color:var(--light)!important;font-family:var(--body)!important;font-size:15px!important;}
.stApp{background:var(--bg0)!important;}

/* ── Nuclear option: force ALL text dark in main area ── */
.main *, div[data-testid="stMain"] *, div[data-testid="block-container"] * {
    color: var(--light) !important;
}

/* ── Hero header with bg image ── */
.hdr {
    position:relative;overflow:hidden;
    border:1px solid #2a4a6a;border-top:2px solid #00c9a7;border-radius:8px;
    padding:32px 40px 28px;margin-bottom:24px;
    background:linear-gradient(120deg,#060b12 0%,#0a1e35 60%,#060b12 100%);
}
.hdr-bg {
    position:absolute;inset:0;
    background-size:cover;background-position:center;
    opacity:.13;filter:saturate(0.6);
    border-radius:8px;
}
.hdr-content{position:relative;z-index:2;}
.hdr h1{font-family:var(--display)!important;font-size:2.5rem!important;font-weight:800!important;
    letter-spacing:.02em!important;color:#e2e8f0!important;margin:0 0 8px!important;line-height:1.15!important;}
.hdr h1 em{color:var(--teal);font-style:normal;}
.hdr .sub{font-family:var(--mono);font-size:.72rem;color:#94a3b8;letter-spacing:.14em;text-transform:uppercase;}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--teal);
    box-shadow:var(--glow-t);margin-right:7px;animation:pulse 2s ease-in-out infinite;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}

/* ── Section label ── */
.slabel{font-family:var(--mono);font-size:.65rem;letter-spacing:.2em;text-transform:uppercase;
    color:#007a65;margin-bottom:12px;display:flex;align-items:center;gap:8px;}
.slabel::before{content:'';flex:0 0 20px;height:1px;background:var(--teal-dim);}

/* ── Metrics row ── */
.mrow{display:flex;gap:10px;margin:14px 0 20px;}
.mtile{flex:1;background:#ffffff;border:1px solid var(--border);border-radius:5px;box-shadow:0 1px 4px rgba(0,0,0,0.08);
    padding:14px 16px;text-align:center;position:relative;overflow:hidden;}
.mtile::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;}
.mtile.tl::before{background:var(--teal)}.mtile.am::before{background:var(--amber)}
.mtile.rs::before{background:var(--rose)}.mtile.cy::before{background:var(--cyan)}
.mtile.gn::before{background:var(--green)}
.mtile .ml{font-family:var(--mono);font-size:.58rem;color:#64748b;letter-spacing:.15em;text-transform:uppercase;margin-bottom:5px;}
.mtile .mv{font-family:var(--display);font-size:1.1rem;font-weight:700;color:#0f172a!important;}

/* ── Insurance-style report ── */
.ins-report {
    background:#fff;color:#1a1a1a;
    border-radius:6px;padding:36px 40px;
    font-family:'Times New Roman',Times,serif;
    font-size:.92rem;line-height:1.8;
    max-height:700px;overflow-y:auto;
    border:2px solid var(--border2);
}
.ins-report::-webkit-scrollbar{width:5px;}
.ins-report::-webkit-scrollbar-track{background:#f0f0f0;}
.ins-report::-webkit-scrollbar-thumb{background:#999;border-radius:3px;}
.ins-header{border-bottom:3px double #333;padding-bottom:14px;margin-bottom:18px;text-align:center;}
.ins-header h2{font-size:1.2rem;font-weight:bold;letter-spacing:.08em;text-transform:uppercase;margin:0 0 4px;}
.ins-header .ins-meta{font-size:.78rem;color:#555;font-style:italic;}
.ins-section{margin:16px 0;}
.ins-section h3{font-size:.92rem;font-weight:bold;text-transform:uppercase;
    letter-spacing:.05em;border-bottom:1px solid #ccc;padding-bottom:4px;margin-bottom:10px;color:#222;}
.ins-field{display:flex;gap:8px;margin:4px 0;}
.ins-field .fk{min-width:200px;font-weight:600;color:#333;}
.ins-field .fv{color:#111;}
.ins-pre{white-space:pre-wrap;font-family:inherit;font-size:.9rem;margin:0;}
.ins-footer{border-top:2px solid #333;margin-top:20px;padding-top:10px;
    font-size:.72rem;color:#666;text-align:center;letter-spacing:.05em;}
.severity-badge{display:inline-block;padding:3px 12px;border-radius:3px;font-weight:bold;font-size:.85rem;}
.sev-Minor{background:#d4edda;color:#155724;}
.sev-Moderate{background:#fff3cd;color:#856404;}
.sev-Major{background:#ffe0b2;color:#7c4700;}
.sev-Catastrophic{background:#f8d7da;color:#721c24;}
.reoc-Safe{background:#d4edda;color:#155724;}
.reoc-Conditional{background:#fff3cd;color:#856404;}
.reoc-Unsafe{background:#f8d7da;color:#721c24;}

/* ── Vision badge ── */
.vbadge{display:inline-flex;align-items:center;gap:6px;background:#e8f5f2;
    border:1px solid var(--teal-dim);border-radius:3px;padding:4px 10px;
    font-family:var(--mono);font-size:.67rem;color:var(--teal);letter-spacing:.1em;
    text-transform:uppercase;margin-bottom:10px;}

/* ── Auto-fill card ── */
.afcard{background:#ffffff;border:1px solid var(--teal);border-radius:5px;box-shadow:0 1px 4px rgba(0,0,0,0.06);
    padding:14px 18px;margin:8px 0;border-left:3px solid var(--teal);}
.afcard .afk{font-family:var(--mono);font-size:.63rem;color:var(--teal);letter-spacing:.12em;
    text-transform:uppercase;margin-bottom:3px;}
.afcard .afv{font-family:var(--display);font-size:1rem;font-weight:700;color:#0f172a!important;}

/* ── Sidebar — keep dark ── */
section[data-testid="stSidebar"]{background:#060b12!important;border-right:1px solid #1e3a52!important;}
section[data-testid="stSidebar"] *{color:#e2e8f0!important;}
section[data-testid="stSidebar"] h2{font-family:var(--display)!important;font-size:.95rem!important;
    font-weight:700!important;letter-spacing:.06em!important;text-transform:uppercase!important;color:#00c9a7!important;}
section[data-testid="stSidebar"] div[data-baseweb="select"]>div,
section[data-testid="stSidebar"] input{background:#162538!important;border-color:#2a4a6a!important;color:#e2e8f0!important;}

/* ── Inputs — light theme ── */
div[data-baseweb="select"]>div,.stTextInput input,.stTextArea textarea,div[data-baseweb="input"]>div>input{
    background:#ffffff!important;border:1.5px solid var(--border2)!important;
    border-radius:4px!important;color:var(--light)!important;font-family:var(--body)!important;font-size:14px!important;}
.stTextInput input:focus,.stTextArea textarea:focus{border-color:var(--teal)!important;box-shadow:0 0 0 2px rgba(0,122,101,0.15)!important;}

/* ── Primary button ── */
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#005a4a,#007a65)!important;
    color:#000!important;border:none!important;border-radius:4px!important;
    font-family:var(--display)!important;font-size:1rem!important;font-weight:700!important;
    letter-spacing:.08em!important;text-transform:uppercase!important;padding:12px 0!important;
    box-shadow:var(--glow-t)!important;transition:all .2s!important;}
.stButton>button[kind="primary"]:hover{filter:brightness(1.1)!important;box-shadow:0 0 36px rgba(0,201,167,.5)!important;}
.stButton>button:disabled{opacity:.4!important;cursor:not-allowed!important;}

/* ── Download button ── */
.stDownloadButton>button{background:var(--bg3)!important;color:var(--amber)!important;
    border:1px solid var(--amber)!important;border-radius:4px!important;
    font-family:var(--display)!important;font-weight:600!important;letter-spacing:.06em!important;}

/* ── Alerts ── */
.stSuccess>div{background:#f0fdf4!important;border:1px solid var(--green)!important;border-radius:4px!important;color:var(--green)!important;}
.stError>div{background:#fff1f2!important;border:1px solid var(--rose)!important;border-radius:4px!important;color:var(--rose)!important;}
.stWarning>div{background:#fffbeb!important;border:1px solid var(--amber)!important;border-radius:4px!important;color:var(--amber)!important;}
.stInfo>div{background:#f0f9ff!important;border:1px solid var(--cyan)!important;border-radius:4px!important;color:var(--cyan)!important;}

/* ── Tabs ── */
button[data-baseweb="tab"]{font-family:var(--display)!important;font-size:.95rem!important;
    font-weight:700!important;letter-spacing:.06em!important;text-transform:uppercase!important;
    color:#64748b!important;background:transparent!important;border:none!important;padding:10px 24px!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--teal)!important;border-bottom:2px solid var(--teal)!important;}
div[data-baseweb="tab-list"]{border-bottom:2px solid var(--border)!important;background:transparent!important;gap:4px!important;}

/* ── File uploader ── */
section[data-testid="stFileUploadDropzone"]{background:#f8fafc!important;
    border:1.5px dashed var(--border2)!important;border-radius:5px!important;}
section[data-testid="stFileUploadDropzone"]:hover{border-color:var(--teal)!important;}
div[data-testid="stSlider"] [role="slider"]{background:var(--teal)!important;}
hr{border-color:var(--border)!important;margin:20px 0!important;}
.footer{font-family:var(--mono);font-size:.63rem;color:#94a3b8;text-align:center;
    letter-spacing:.15em;text-transform:uppercase;padding:24px 0 8px;}


</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────
SEV_COLOR  = {"Minor":"gn","Moderate":"am","Major":"am","Catastrophic":"rs"}
REOC_COLOR = {"Safe":"gn","Conditional":"am","Unsafe":"rs"}

def _tile(label, value, color="cy"):
    return f'<div class="mtile {color}"><div class="ml">{label}</div><div class="mv">{value}</div></div>'

def render_metrics(disaster, severity, reoccupancy, mode):
    sc = SEV_COLOR.get(severity, "cy")
    rc = REOC_COLOR.get(reoccupancy, "cy")
    st.markdown(
        '<div class="mrow">'
        + _tile("Input Mode",   mode,        "tl")
        + _tile("Disaster",     disaster,    "cy")
        + _tile("Severity",     severity,    sc)
        + _tile("Re-occupancy", reoccupancy, rc)
        + '</div>', unsafe_allow_html=True
    )

def _infer_location_from_filename(filename: str) -> str:
    """Try to extract a location hint from xView2-style filenames."""
    fn = filename.lower()
    # xView2 pattern: hurricane-harvey_00000001_post_disaster.png
    known = {
        "harvey":"Houston, Texas","matthew":"Southeast US Coast",
        "michael":"Panama City, Florida","florence":"Wilmington, North Carolina",
        "palu":"Palu, Indonesia","mexico":"Mexico City, Mexico",
        "nepal":"Kathmandu, Nepal","midwest":"Midwest, USA",
        "socal":"Southern California","santa-rosa":"Santa Rosa, California",
        "woolsey":"Malibu, California","paradise":"Paradise, California",
        "joplin":"Joplin, Missouri","moore":"Moore, Oklahoma",
        "guatemala":"Guatemala","lower-puna":"Puna, Hawaii",
        "portugal":"Portugal",
    }
    for key, loc in known.items():
        if key in fn:
            return loc
    return ""

def _infer_disaster_from_filename(filename: str) -> str | None:
    fn = filename.lower()
    mapping = {
        "hurricane":"Hurricane","flood":"Flood","tornado":"Tornado",
        "wildfire":"Wildfire","fire":"Wildfire","earthquake":"Earthquake",
        "tsunami":"Tsunami","harvey":"Hurricane","matthew":"Hurricane",
        "michael":"Hurricane","florence":"Hurricane","palu":"Earthquake",
        "nepal":"Earthquake","mexico":"Earthquake","midwest":"Flood",
        "socal":"Wildfire","santa-rosa":"Wildfire","woolsey":"Wildfire",
        "paradise":"Wildfire","joplin":"Tornado","moore":"Tornado",
    }
    for key, dtype in mapping.items():
        if key in fn:
            return dtype
    return None

def _severity_css(s: str) -> str:
    return f'<span class="severity-badge sev-{s}">{s}</span>'

def _reoc_css(r: str) -> str:
    clean = r.split()[0] if r else "Unknown"
    return f'<span class="severity-badge reoc-{clean}">{r}</span>'

def render_insurance_report(report_text: str, damage_input: dict, severity: str, reoccupancy: str):
    """Render report as styled insurance document HTML."""
    from datetime import datetime
    now = datetime.now().strftime("%B %d, %Y — %H:%M hrs")

    # Parse sections from report text
    def extract_section(text, num):
        pattern = rf"{num}\.\s+[A-Z ]+\n(.*?)(?=\n\d+\.|$)"
        m = re.search(pattern, text, re.DOTALL)
        return m.group(1).strip() if m else ""

    raw_sections = {}
    for i in range(1, 7):
        raw_sections[i] = extract_section(report_text, i)

    s_color = {"Minor":"#155724","Moderate":"#856404","Major":"#7c4700","Catastrophic":"#721c24"}.get(severity,"#333")
    s_bg    = {"Minor":"#d4edda","Moderate":"#fff3cd","Major":"#ffe0b2","Catastrophic":"#f8d7da"}.get(severity,"#eee")
    r_color = {"Safe":"#155724","Conditional":"#856404","Unsafe":"#721c24"}.get(reoccupancy.split()[0],"#333")
    r_bg    = {"Safe":"#d4edda","Conditional":"#fff3cd","Unsafe":"#f8d7da"}.get(reoccupancy.split()[0],"#eee")

    html = f"""
<div class="ins-report">
  <div class="ins-header">
    <div style="font-size:.8rem;color:#888;letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px;">
      OFFICIAL FIELD ASSESSMENT DOCUMENT
    </div>
    <h2>Disaster Damage Assessment Report</h2>
    <div class="ins-meta">
      Report Date: {now} &nbsp;|&nbsp;
      Disaster: <strong>{damage_input.get("disaster_type","—")}</strong> &nbsp;|&nbsp;
      Location: <strong>{damage_input.get("location","—")}</strong>
    </div>
  </div>

  <!-- Property Info -->
  <div class="ins-section">
    <h3>📋 Property &amp; Incident Details</h3>
    <table style="width:100%;border-collapse:collapse;font-size:.88rem;">
      <tr><td style="padding:4px 8px;width:50%;border:1px solid #ddd;font-weight:600;">Disaster Type</td>
          <td style="padding:4px 8px;border:1px solid #ddd;">{damage_input.get("disaster_type","—")}</td></tr>
      <tr style="background:#f9f9f9;"><td style="padding:4px 8px;border:1px solid #ddd;font-weight:600;">Location</td>
          <td style="padding:4px 8px;border:1px solid #ddd;">{damage_input.get("location","—")}</td></tr>
      <tr><td style="padding:4px 8px;border:1px solid #ddd;font-weight:600;">Building Type</td>
          <td style="padding:4px 8px;border:1px solid #ddd;">{damage_input.get("building_type","—")}</td></tr>
      <tr style="background:#f9f9f9;"><td style="padding:4px 8px;border:1px solid #ddd;font-weight:600;">Damage Level</td>
          <td style="padding:4px 8px;border:1px solid #ddd;">
            <span style="background:{s_bg};color:{s_color};padding:2px 10px;border-radius:3px;font-weight:bold;">
              {damage_input.get("damage_level","—")}
            </span>
          </td></tr>
      <tr><td style="padding:4px 8px;border:1px solid #ddd;font-weight:600;">Affected Area</td>
          <td style="padding:4px 8px;border:1px solid #ddd;">{damage_input.get("affected_area","—")}</td></tr>
    </table>
  </div>

  <!-- Full report text, section by section -->
  <div class="ins-section">
    <h3>1. Executive Summary</h3>
    <p class="ins-pre">{raw_sections.get(1, report_text[:400])}</p>
  </div>

  <div class="ins-section">
    <h3>2. Damage Severity Assessment</h3>
    <pre class="ins-pre">{raw_sections.get(2, "")}</pre>
  </div>

  <div class="ins-section">
    <h3>3. Structural Impact Analysis</h3>
    <pre class="ins-pre">{raw_sections.get(3, "")}</pre>
  </div>

  <div class="ins-section">
    <h3>4. Risk Evaluation</h3>
    <pre class="ins-pre">{raw_sections.get(4, "")}</pre>
  </div>

  <div class="ins-section">
    <h3>5. Recommended Actions</h3>
    <pre class="ins-pre">{raw_sections.get(5, "")}</pre>
  </div>

  <div class="ins-section">
    <h3>6. Confidence Level</h3>
    <pre class="ins-pre">{raw_sections.get(6, "")}</pre>
  </div>

  <!-- Summary badges -->
  <div style="margin-top:20px;padding:14px;background:#f4f4f4;border-radius:4px;border:1px solid #ccc;display:flex;gap:24px;align-items:center;">
    <div><span style="font-size:.75rem;font-weight:600;color:#555;text-transform:uppercase;letter-spacing:.05em;">Overall Severity</span><br>
      <span style="background:{s_bg};color:{s_color};padding:3px 14px;border-radius:3px;font-weight:bold;font-size:1rem;">{severity}</span>
    </div>
    <div><span style="font-size:.75rem;font-weight:600;color:#555;text-transform:uppercase;letter-spacing:.05em;">Re-occupancy Status</span><br>
      <span style="background:{r_bg};color:{r_color};padding:3px 14px;border-radius:3px;font-weight:bold;font-size:1rem;">{reoccupancy}</span>
    </div>
    <div style="flex:1;text-align:right;font-size:.75rem;color:#888;font-style:italic;">
      Generated by AI — for review by a licensed assessor
    </div>
  </div>

  <div class="ins-footer">
    This report is generated by an AI system and is intended as a draft assessment only.<br>
    Final determinations must be made by a licensed structural engineer or insurance adjuster.
  </div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def run_and_display(damage_input: dict, mode: str):
    """Validate → build prompt → call LLM → display insurance report."""
    errors = validate_input(damage_input)
    if errors:
        for e in errors:
            st.error(f"⚠️ {e}")
        return
    if not check_ollama_running():
        st.error("Ollama is not running. Start it: `ollama serve`")
        return

    user_prompt = build_user_prompt(damage_input)
    with st.spinner(f"Generating report via `{model_tag}`… (20–60 s on CPU)"):
        try:
            report_text = generate_report(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=model_tag,
                temperature=temperature,
            )
        except Exception as e:
            st.error(f"Generation failed: {e}")
            return

    st.success("✅ Report generated successfully!")
    severity    = extract_severity(report_text)
    reoccupancy = extract_reoccupancy(report_text)

    render_metrics(damage_input.get("disaster_type","—"), severity, reoccupancy, mode)

    st.markdown('<div class="slabel">Insurance Assessment Report</div>', unsafe_allow_html=True)
    render_insurance_report(report_text, damage_input, severity, reoccupancy)
    st.markdown("")

    st.download_button(
        label="⬇️  Download Report (.txt)",
        data=report_text,
        file_name=(
            f"damage_report_{damage_input.get('disaster_type','').lower()}_"
            f"{damage_input.get('location','').replace(' ','_')}.txt"
        ),
        mime="text/plain",
    )
    if save_to_disk:
        p = save_report(report_text, damage_input)
        st.info(f"Saved to: `{p}`")


# ── Dynamic header with disaster bg ────────────────────────────────────────
def render_header(disaster_type: str = "Other"):
    bg_url = DISASTER_BG.get(disaster_type, DISASTER_BG["Other"])
    st.markdown(f"""
<div class="hdr">
  <div class="hdr-bg" style="background-image:url('{bg_url}');"></div>
  <div class="hdr-content">
    <h1>🛰️ <em>Disaster</em> Damage Report Generator</h1>
    <div class="sub">
      <span class="dot"></span>
      Local inference &nbsp;·&nbsp; Qwen via Ollama &nbsp;·&nbsp; No cloud APIs &nbsp;·&nbsp; Vision + Text input
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# Initial header
if "header_disaster" not in st.session_state:
    st.session_state.header_disaster = "Other"
render_header(st.session_state.header_disaster)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    model_tag    = st.text_input("Ollama model tag", value=DEFAULT_MODEL)
    temperature  = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05,
                             help="Lower = more structured/deterministic output")
    save_to_disk = st.checkbox("Save report to disk", value=False)

    st.divider()
    st.markdown("## 🔬 Vision Model")
    selected_seg_label = st.selectbox(
        "Segmentation model",
        list(SEG_MODELS.keys()),
        help=(
            "Auto = OpenCV heuristics (always available, no GPU needed).\n"
            "PTH models are xView2 DeepLabV3+/EfficientNet-B5 checkpoints — place the\n"
            ".pth file in the project root. Requires torch + segmentation-models-pytorch."
        )
    )
    selected_seg_path = SEG_MODELS[selected_seg_label]

    # Show whether pth file exists
    if selected_seg_path:
        if Path(selected_seg_path).exists():
            st.success(f"✓ {selected_seg_path} found")
        else:
            st.warning(f"⚠️ {selected_seg_path} not found in project root")

        # ── Dependency status for DL models ─────────────────────────────
        st.markdown("**DL dependencies:**")
        def _dep(label, pkg):
            try:
                __import__(pkg)
                st.success(f"✓ {label}")
                return True
            except ImportError:
                st.error(f"✗ {label} missing")
                return False
        ok_t = _dep("torch",   "torch")
        ok_s = _dep("segmentation-models-pytorch", "segmentation_models_pytorch")
        ok_a = _dep("albumentations", "albumentations")
        if not (ok_t and ok_s and ok_a):
            st.code(
                "pip install torch torchvision "
                "segmentation-models-pytorch albumentations",
                language="bash"
            )

    st.divider()
    st.markdown("## 🔌 Ollama Status")
    if check_ollama_running():
        st.success("✓ Ollama is running")
    else:
        st.error("✗ Not running — start with:\n```\nollama serve\n```")

    st.divider()
    st.markdown("## 📦 Pull model")
    st.code("ollama pull qwen2.5:3b", language="bash")

    st.divider()
    st.markdown("""
**Tab 1 — Manual Form**  
Fill in every field for a fully controlled report.

**Tab 2 — Image Upload** ⭐  
Drop any disaster image → vision auto-fills ALL fields → review & generate. No manual typing needed.
    """)

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📋  Manual Form Input", "🖼️  Image Upload (Vision)"])

# ════════════════════════════════════════════════════════════
# TAB 1 — MANUAL FORM  (styled with background imagery)
# ════════════════════════════════════════════════════════════
with tab1:

    # ── Extra CSS just for the manual form ──────────────────
    st.markdown("""
<style>
/* ── Background image strip ── */
.mf-shell {
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border2);
    margin-bottom: 18px;
}
.mf-bg {
    position: absolute; inset: 0;
    display: grid; grid-template-columns: 1fr 1fr 1fr;
    pointer-events: none; z-index: 0;
}
.mf-bg div {
    background-size: cover;
    background-position: center;
    opacity: 0.12;
    filter: saturate(0.55);
}
.mf-overlay {
    position: absolute; inset: 0; pointer-events: none; z-index: 1;
    background: linear-gradient(180deg,
        rgba(6,11,18,0.05) 0%,
        rgba(6,11,18,0.70) 55%,
        rgba(6,11,18,0.97) 100%);
}
.mf-inner { position: relative; z-index: 2; padding: 22px 26px 10px; }

/* ── Form section label ── */
.mf-badge {
    display: inline-flex; align-items: center; gap: 8px;
    font-family: var(--mono); font-size: 0.63rem;
    letter-spacing: .18em; text-transform: uppercase; color: var(--teal);
    margin-bottom: 6px;
}
.mf-badge-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--teal); display: inline-block;
    animation: pulse 2s ease-in-out infinite;
}
.mf-title {
    font-family: var(--display) !important;
    font-size: 1.45rem !important; font-weight: 800 !important;
    color: var(--light) !important; margin-bottom: 2px !important;
}
.mf-title em { color: var(--teal); font-style: normal; }
.mf-sub {
    font-size: 0.77rem; color: var(--slate); margin-bottom: 18px;
    font-family: var(--body);
}

/* ── Disaster type pill bar ── */
.disaster-pills {
    display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 20px;
}
.dpill {
    font-family: var(--mono);
    font-size: 0.62rem; font-weight: 600;
    letter-spacing: .12em; text-transform: uppercase;
    padding: 5px 12px; border-radius: 20px; cursor: default;
    border: 1px solid var(--border2);
    color: var(--slate);
    background: rgba(255,255,255,0.03);
    display: inline-block;
}
.dpill-Flood     { background:rgba(56,189,248,.12); color:#38bdf8; border-color:rgba(56,189,248,.30); }
.dpill-Hurricane { background:rgba(251,191,36,.12); color:#fbbf24; border-color:rgba(251,191,36,.30); }
.dpill-Earthquake{ background:rgba(167,139,250,.12);color:#a78bfa; border-color:rgba(167,139,250,.30); }
.dpill-Wildfire  { background:rgba(251,146,60,.15); color:#fb923c; border-color:rgba(251,146,60,.35); }
.dpill-Tornado   { background:rgba(148,163,184,.12);color:#94a3b8; border-color:rgba(148,163,184,.30); }
.dpill-Tsunami   { background:rgba(52,211,153,.12); color:#34d399; border-color:rgba(52,211,153,.30); }
.dpill-Other     { background:rgba(255,255,255,.06); color:#94a3b8; border-color:var(--border2); }
.dpill-active    {
    box-shadow: 0 0 14px rgba(0,201,167,.25);
    background: rgba(0,201,167,.18) !important;
    color: var(--teal) !important;
    border-color: var(--teal) !important;
}

/* ── Field cards grid ── */
.mf-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.mf-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 13px 15px 11px;
    transition: border-color .2s;
}
.mf-card:hover { border-color: var(--teal-dim); }
.mf-card-full { grid-column: 1 / -1; }
.mf-card .fld-label {
    font-family: var(--mono);
    font-size: 0.60rem; font-weight: 600;
    letter-spacing: .15em; text-transform: uppercase;
    color: var(--slate); margin-bottom: 7px;
    display: flex; align-items: center; gap: 6px;
}
.fld-icon { font-size: 13px; }

/* ── Severity pills inside card ── */
.sev-track { display: flex; gap: 7px; }
.sev-pill {
    flex: 1; text-align: center; padding: 7px 4px;
    border-radius: 5px; font-family: var(--mono);
    font-size: 0.65rem; font-weight: 600; letter-spacing: .08em;
    border: 1px solid transparent;
}
.sev-Minor    { background:rgba(52,211,153,.12); color:#34d399; border-color:rgba(52,211,153,.25); }
.sev-Moderate { background:rgba(251,191,36,.12); color:#fbbf24; border-color:rgba(251,191,36,.25); }
.sev-Major    { background:rgba(251,146,60,.13); color:#fb923c; border-color:rgba(251,146,60,.30); }
.sev-Catastrophic { background:rgba(244,63,94,.15); color:#f43f5e; border-color:rgba(244,63,94,.35);
    box-shadow: 0 0 10px rgba(244,63,94,.12); }

/* ── Divider inside form ── */
.mf-divider {
    grid-column: 1/-1;
    height: 1px; background: var(--border);
    margin: 4px 0 2px;
}
</style>
""", unsafe_allow_html=True)

    # Current disaster selection from session state (for pill highlight)
    if "f_disaster_val" not in st.session_state:
        st.session_state.f_disaster_val = "Flood"

    # ── Background image strip — 3 panels from different disasters ──
    _d = st.session_state.f_disaster_val
    _bg_urls = list(DISASTER_BG.values())
    _bg1 = DISASTER_BG.get(_d, _bg_urls[0])
    _bg2 = _bg_urls[2]   # earthquake
    _bg3 = _bg_urls[3]   # wildfire

    # Pill HTML for disaster type legend
    _pills_html = '<div class="disaster-pills">'
    for opt in DISASTER_OPTIONS:
        active_cls = " dpill-active" if opt == _d else ""
        _pills_html += f'<span class="dpill dpill-{opt}{active_cls}">{opt}</span>'
    _pills_html += '</div>'

    # Severity summary pills (read-only display)
    _sev_val = st.session_state.get("f_damage_val", "Moderate")
    _sev_html = '<div class="sev-track">'
    for s in DAMAGE_OPTIONS:
        active_style = " box-shadow:0 0 0 2px var(--teal);" if s == _sev_val else ""
        _sev_html += f'<div class="sev-pill sev-{s}" style="{active_style}">{s}</div>'
    _sev_html += '</div>'

    st.markdown(f"""
<div class="mf-shell">
  <div class="mf-bg">
    <div style="background-image:url('{_bg1}');"></div>
    <div style="background-image:url('{_bg2}');"></div>
    <div style="background-image:url('{_bg3}');"></div>
  </div>
  <div class="mf-overlay"></div>
  <div class="mf-inner">
    <div class="mf-badge"><span class="mf-badge-dot"></span> Damage Input Fields</div>
    <div class="mf-title">Manual <em>Assessment</em> Form</div>
    <div class="mf-sub">Complete every field — the model generates a report based exactly on what you enter.</div>
    {_pills_html}
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Actual Streamlit form fields ─────────────────────────────────
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown('<div class="mf-card"><div class="fld-label"><span class="fld-icon">🌪️</span> Disaster Type</div>', unsafe_allow_html=True)
        f_disaster = st.selectbox("Disaster Type", DISASTER_OPTIONS,
                                  key="f_disaster", label_visibility="collapsed")
        st.session_state.f_disaster_val = f_disaster
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="mf-card" style="margin-top:12px;"><div class="fld-label"><span class="fld-icon">📍</span> Location</div>', unsafe_allow_html=True)
        f_location = st.text_input("Location", placeholder="e.g., Baton Rouge, Louisiana",
                                   key="f_location", label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="mf-card" style="margin-top:12px;"><div class="fld-label"><span class="fld-icon">🏛️</span> Building Type</div>', unsafe_allow_html=True)
        f_building = st.selectbox("Building Type", BUILDING_OPTIONS,
                                  key="f_building", label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="mf-card"><div class="fld-label"><span class="fld-icon">📐</span> Affected Area</div>', unsafe_allow_html=True)
        f_area = st.text_input("Affected Area", placeholder="e.g., 70% or ground floor only",
                               key="f_area", label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="mf-card" style="margin-top:12px;"><div class="fld-label"><span class="fld-icon">🏗️</span> Structural Damage Observed</div>', unsafe_allow_html=True)
        f_structural = st.text_area("Structural Damage Observed",
            placeholder="Describe cracks, collapses, roof damage, foundation issues…",
            height=120, key="f_structural", label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Damage level — full width styled card ───────────────────────
    st.markdown('<div class="mf-card" style="margin-top:12px;">', unsafe_allow_html=True)
    st.markdown('<div class="fld-label"><span class="fld-icon">⚠️</span> Damage Level</div>', unsafe_allow_html=True)
    f_damage = st.select_slider("Damage Level", options=DAMAGE_OPTIONS,
                                value="Moderate", key="f_damage", label_visibility="collapsed")
    st.session_state.f_damage_val = f_damage
    # Colored pill row showing current selection
    _sev_display = ""
    for s in DAMAGE_OPTIONS:
        ring = "outline: 2px solid #00c9a7; outline-offset:2px;" if s == f_damage else ""
        _sev_display += f'<div class="sev-pill sev-{s}" style="{ring}">{s}</div>'
    st.markdown(f'<div class="sev-track" style="margin-top:8px;">{_sev_display}</div>',
                unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Surrounding damage — full width ─────────────────────────────
    st.markdown('<div class="mf-card" style="margin-top:12px;">', unsafe_allow_html=True)
    st.markdown('<div class="fld-label"><span class="fld-icon">🌍</span> Surrounding / Context Damage</div>', unsafe_allow_html=True)
    f_surrounding = st.text_area("Surrounding / Context Damage",
        placeholder="Adjacent buildings, roads, utilities, environment…",
        height=100, key="f_surrounding", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    if st.button("⚡  Generate Report", type="primary", use_container_width=True, key="btn_form"):
        st.session_state.header_disaster = f_disaster
        run_and_display({
            "disaster_type":     f_disaster,
            "location":          f_location,
            "building_type":     f_building,
            "damage_level":      f_damage,
            "affected_area":     f_area,
            "structural_damage": f_structural,
            "surrounding_damage":f_surrounding,
        }, mode="Manual Form")

# ════════════════════════════════════════════════════════════
# TAB 2 — IMAGE UPLOAD (auto-fill everything)
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="slabel">Vision Analysis Pipeline — Auto-fill</div>', unsafe_allow_html=True)
    st.caption(
        "Upload any disaster image. Vision auto-fills ALL fields including disaster type, "
        "location (from filename), damage level, affected area, and structural notes. "
        "Review and override any field before generating."
    )

    # ── State init ────────────────────────────────────────────────────────
    for key in ["last_file_id","vision_result","disaster_hint","auto_disaster",
                "auto_location","auto_building","auto_damage","auto_area",
                "auto_structural","auto_surrounding"]:
        if key not in st.session_state:
            st.session_state[key] = None

    uploaded = st.file_uploader(
        "Drop disaster image here",
        type=["jpg","jpeg","png","tif","tiff","bmp","webp"],
        help="xView2 satellite tiles, aerial photos, ground photos — any disaster imagery",
    )

    if uploaded is not None:
        # ── Include selected model in cache key so switching models re-runs vision ──
        file_id = f"{uploaded.name}_{uploaded.size}_{selected_seg_path or 'opencv'}"

        if file_id != st.session_state.last_file_id:
            # New file OR model changed — run vision
            st.session_state.last_file_id = file_id

            # Override seg model path in vision module
            import vision as _vision_mod
            if selected_seg_path:
                # Put chosen model first so _find_seg_model() picks it
                _vision_mod.SEG_MODEL_PATHS = [selected_seg_path] + [
                    p for p in _vision_mod.SEG_MODEL_PATHS if p != selected_seg_path
                ]
            else:
                # Auto / OpenCV — clear all DL paths so OpenCV heuristics run
                _vision_mod.SEG_MODEL_PATHS = []

            with st.spinner(f"🔬 Analysing with {selected_seg_label}…"):
                try:
                    raw    = analyze_image_bytes(uploaded.read(), uploaded.name)
                    method = raw.pop("_analysis_method", "unknown")
                    score  = raw.pop("_damage_score", None)
                    hint   = raw.pop("_disaster_hint", None)
                    n_bldg = raw.pop("_seg_buildings", None)
                    heatmap_b64 = raw.pop("_heatmap_b64", None)

                    # Auto-infer from filename
                    fn_disaster  = _infer_disaster_from_filename(uploaded.name)
                    fn_location  = _infer_location_from_filename(uploaded.name)

                    resolved_disaster = fn_disaster or hint or "Flood"

                    st.session_state.vision_result    = raw
                    st.session_state.disaster_hint    = hint
                    st.session_state.auto_disaster    = resolved_disaster
                    st.session_state.auto_location    = fn_location
                    st.session_state.auto_building    = "Residential (Single-family)"
                    st.session_state.auto_damage      = raw.get("damage_level","Moderate")
                    st.session_state.auto_area        = raw.get("affected_area","")
                    st.session_state.auto_structural  = raw.get("structural_damage","")
                    st.session_state.auto_surrounding = raw.get("surrounding_damage","")

                    badge_suffix = f"  ·  score {score:.4f}" if score else ""
                    if n_bldg is not None:
                        badge_suffix += f"  ·  {n_bldg} buildings"
                    st.session_state._vision_badge = f"⬡ {method}" + badge_suffix
                    st.session_state._vision_ok    = True
                    st.session_state._heatmap_b64  = heatmap_b64
                except Exception as e:
                    import traceback
                    st.session_state._vision_ok = False
                    st.error(f"Vision failed: {e}")
                    st.code(traceback.format_exc(), language="text")

        # ── Display ────────────────────────────────────────────────────────
        img_col, form_col = st.columns([1, 1], gap="large")

        with img_col:
            hm = st.session_state.get("_heatmap_b64")
            if hm:
                tab_orig, tab_heat = st.tabs(["📷 Original", "🌡️ Damage Heatmap"])
                with tab_orig:
                    st.image(uploaded, caption=f"{uploaded.name}  ({uploaded.size//1024} KB)",
                             use_container_width=True)
                with tab_heat:
                    import base64
                    hm_bytes = base64.b64decode(hm)
                    st.image(hm_bytes,
                             caption="Seg heatmap — blue=low · red=high  |  contours: 🟢 none · 🟡 minor · 🟠 major · 🔴 destroyed",
                             use_container_width=True)
            else:
                st.image(uploaded, caption=f"{uploaded.name}  ({uploaded.size//1024} KB)",
                         use_container_width=True)

            if st.session_state.get("_vision_ok"):
                vr = st.session_state.vision_result or {}
                st.markdown(f'<div class="vbadge">{st.session_state._vision_badge}</div>', unsafe_allow_html=True)
                st.success(f"✓ **{vr.get('damage_level','?')}** damage — ~{vr.get('affected_area','?')} affected")
                if st.session_state.disaster_hint:
                    st.info(f"📡 Pixel pattern suggests: **{st.session_state.disaster_hint}**")
                if st.session_state.auto_location:
                    st.info(f"📍 Location from filename: **{st.session_state.auto_location}**")

                # Show auto-filled summary cards
                st.markdown("")
                st.markdown('<div class="slabel">Auto-filled values</div>', unsafe_allow_html=True)
                cards_html = ""
                cards_html += f'<div class="afcard"><div class="afk">Disaster Type</div><div class="afv">{st.session_state.auto_disaster}</div></div>'
                cards_html += f'<div class="afcard"><div class="afk">Damage Level</div><div class="afv">{st.session_state.auto_damage}</div></div>'
                cards_html += f'<div class="afcard"><div class="afk">Affected Area</div><div class="afv">{st.session_state.auto_area}</div></div>'
                st.markdown(cards_html, unsafe_allow_html=True)

        with form_col:
            st.markdown("**Review & edit auto-filled fields before generating**")
            st.caption("All fields are pre-populated from vision + filename analysis. Override anything needed.")

            # Disaster type (auto-selected)
            auto_dis = st.session_state.auto_disaster or "Flood"
            dis_idx  = DISASTER_OPTIONS.index(auto_dis) if auto_dis in DISASTER_OPTIONS else 0
            i_disaster = st.selectbox("Disaster Type", DISASTER_OPTIONS, index=dis_idx, key="i_disaster")

            # Location (auto from filename)
            i_location = st.text_input(
                "Location",
                value=st.session_state.auto_location or "",
                placeholder="e.g., Houston, Texas",
                key="i_location"
            )

            # Building type
            i_building = st.selectbox("Building Type", BUILDING_OPTIONS, key="i_building")

            st.markdown("---")
            st.markdown("**Vision-detected damage fields** *(editable)*")

            auto_dmg = st.session_state.auto_damage or "Moderate"
            dmg_idx  = DAMAGE_OPTIONS.index(auto_dmg) if auto_dmg in DAMAGE_OPTIONS else 1
            i_damage = st.select_slider("Damage Level", options=DAMAGE_OPTIONS,
                                        value=DAMAGE_OPTIONS[dmg_idx], key="i_damage")

            i_area   = st.text_input("Affected Area",
                                     value=st.session_state.auto_area or "",
                                     key="i_area")
            i_struct = st.text_area("Structural Damage",
                                    value=st.session_state.auto_structural or "",
                                    height=95, key="i_struct")
            i_surr   = st.text_area("Surrounding Damage",
                                    value=st.session_state.auto_surrounding or "",
                                    height=95, key="i_surr")

        st.markdown("")
        if st.button("⚡  Analyse & Generate Report", type="primary",
                     use_container_width=True, key="btn_img"):
            st.session_state.header_disaster = i_disaster
            run_and_display({
                "disaster_type":     i_disaster,
                "location":          i_location or "Unknown — image analysis",
                "building_type":     i_building,
                "damage_level":      i_damage,
                "affected_area":     i_area  or "Unknown",
                "structural_damage": i_struct or "Analysed from image",
                "surrounding_damage":i_surr  or "Estimated from image analysis",
            }, mode="Image Vision")
    else:
        # No image yet — show placeholder with background imagery
        st.markdown("""
<div style="display:flex;gap:12px;margin:20px 0;">
  <div style="flex:1;border-radius:6px;overflow:hidden;height:200px;
      background:url('https://images.unsplash.com/photo-1547683905-f686c993aae5?w=600&q=70') center/cover;
      opacity:.7;"></div>
  <div style="flex:1;border-radius:6px;overflow:hidden;height:200px;
      background:url('https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=600&q=70') center/cover;
      opacity:.7;"></div>
  <div style="flex:1;border-radius:6px;overflow:hidden;height:200px;
      background:url('https://images.unsplash.com/photo-1473073899705-e7b1055a7419?w=600&q=70') center/cover;
      opacity:.7;"></div>
</div>
<div style="text-align:center;color:#94a3b8;font-family:'IBM Plex Mono',monospace;font-size:.8rem;letter-spacing:.1em;">
  ↑ &nbsp; Upload a satellite / aerial / ground-level disaster image above to begin
</div>
""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<hr>
<div class="footer">
  Local Inference &nbsp;·&nbsp; Qwen via Ollama &nbsp;·&nbsp; No cloud APIs &nbsp;·&nbsp;
  Vision: OpenCV / DeepLabV3+ (xView2 checkpoints)
</div>
""", unsafe_allow_html=True)