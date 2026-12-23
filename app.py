"""
app.py - VideoBot AI (Option 2: Luminous Twilight Glass UI)

Views:
  "home"      -> Intro landing page (walking robo-cat + glass welcome banner + 2 pill buttons)
  "tutorials" -> Simple step-by-step Tutorials walkthrough with Back to Intro button
  "workspace" -> Add video/URL -> live transcript box -> bullet summary -> ask questions -> PDF
  "library"   -> Past analyses from the current session

Backend contract (unchanged):
  run_pipeline(source=...)  -> dict with title, summary, action_items, key_decisions,
                               open_questions, transcript, rag_chain
  ask_question(chain, question, response_style="English") -> str
"""

import base64
import inspect
import json
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF

from core.rag_engine import ask_question, load_rag_chain
from main import run_pipeline

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VideoBot AI — Smart Video AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODE_YT, MODE_FILE = "🔗 YouTube link", "📁 Upload a file"
TABS = ["📝 Transcript", "✨ Summary", "💬 Ask Questions", "📥 More & PDF"]

DEFAULTS = {
    "view": "home",
    "dark_mode": False,  # Default: Luminous Twilight Glass (mid-tone, airy)
    "result": None,
    "rag_chain": None,
    "messages": [],
    "source_label": "",
    "pending_question": None,
    "library": [],
    "active_id": None,
    "input_mode": MODE_YT,
    "result_tab": TABS[1],
    "auto_speak_tutorial": False,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def load_asset_data_uri(*filenames: str) -> str | None:
    """Load the first matching file from static/ or assets/ as a base64 data URI.
    Base64 works reliably on both local Streamlit and Streamlit Community Cloud.
    """
    for folder in ("static", "assets"):
        for filename in filenames:
            path = BASE_DIR / folder / filename
            if path.is_file():
                mime = MIME_TYPES.get(path.suffix.lower(), "image/png")
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:{mime};base64,{encoded}"
    return None


PALETTES = {
    # Option 2: Luminous Twilight Glass (mid-tone slate + periwinkle + soft rose-lavender)
    "light": dict(
        scrim_top="rgba(24, 30, 56, 0.30)",
        scrim_bottom="rgba(18, 24, 46, 0.48)",
        fallback_bg="linear-gradient(128deg, #7f9ec4 0%, #8f93c9 50%, #ad91c8 100%)",
        sidebar="rgba(28, 32, 62, 0.88)",
        glass="rgba(36, 40, 74, 0.50)",
        glass_strong="rgba(36, 40, 74, 0.68)",
        glass_light="rgba(244, 246, 255, 0.22)",
        glass_banner="linear-gradient(135deg, rgba(58, 54, 108, 0.72) 0%, rgba(112, 74, 134, 0.62) 100%)",
        glass_border="rgba(255, 255, 255, 0.34)",
        glass_border_soft="rgba(255, 255, 255, 0.20)",
        text="#ffffff",
        muted="rgba(236, 239, 255, 0.86)",
        input_bg="rgba(22, 26, 52, 0.58)",
        pill_sec_bg="rgba(244, 246, 255, 0.24)",
        pill_sec_hover="rgba(244, 246, 255, 0.34)",
        accent_grad="linear-gradient(135deg, #5d6ff2 0%, #9b6ee8 52%, #d471b8 100%)",
        accent_solid="#8b7cf6",
        accent_glow="rgba(155, 110, 232, 0.42)",
        table_head="rgba(48, 52, 92, 0.78)",
        shadow="0 18px 46px -18px rgba(14, 18, 42, 0.55)",
        shadow_soft="0 10px 28px -12px rgba(14, 18, 42, 0.40)",
        cat_body="#f2f4ff",
        cat_shade="#cbd2f3",
        cat_visor="#222548",
        cat_glow="#7ce8ff",
        cat_trim="#8b82e8",
        cat_line="#3a3d6b",
    ),
    # Deeper Twilight Glass (optional toggle for night reading)
    "dark": dict(
        scrim_top="rgba(16, 20, 42, 0.62)",
        scrim_bottom="rgba(12, 15, 34, 0.76)",
        fallback_bg="linear-gradient(128deg, #273256 0%, #342f5d 52%, #4a315e 100%)",
        sidebar="rgba(17, 20, 42, 0.94)",
        glass="rgba(24, 27, 54, 0.66)",
        glass_strong="rgba(22, 25, 50, 0.80)",
        glass_light="rgba(220, 224, 255, 0.14)",
        glass_banner="linear-gradient(135deg, rgba(42, 38, 86, 0.82) 0%, rgba(92, 54, 114, 0.74) 100%)",
        glass_border="rgba(220, 224, 255, 0.24)",
        glass_border_soft="rgba(220, 224, 255, 0.14)",
        text="#f6f7ff",
        muted="rgba(210, 215, 245, 0.80)",
        input_bg="rgba(14, 17, 36, 0.74)",
        pill_sec_bg="rgba(220, 224, 255, 0.16)",
        pill_sec_hover="rgba(220, 224, 255, 0.26)",
        accent_grad="linear-gradient(135deg, #5466e8 0%, #8e61e0 52%, #c962ac 100%)",
        accent_solid="#9384fa",
        accent_glow="rgba(142, 97, 224, 0.45)",
        table_head="rgba(34, 38, 72, 0.88)",
        shadow="0 20px 50px -18px rgba(4, 6, 20, 0.72)",
        shadow_soft="0 12px 30px -14px rgba(4, 6, 20, 0.56)",
        cat_body="#e8ecff",
        cat_shade="#b4bde8",
        cat_visor="#171934",
        cat_glow="#6be4ff",
        cat_trim="#998bf5",
        cat_line="#2c2f58",
    ),
}



def inject_theme(light: bool) -> bool:
    """Inject Option 2 CSS and load assets/videobot_v2_bg.png if present. Returns True if image loaded."""
    p = PALETTES["light" if light else "dark"]
    bg_uri = load_asset_data_uri("videobot_v2_bg.png", "videobot_v2_bg.jpg", "videobot_v2_bg.webp")
    scrim = f"linear-gradient(180deg, {p['scrim_top']}, {p['scrim_bottom']})"
    if bg_uri:
        app_bg = f"{scrim}, url('{bg_uri}')"
    else:
        app_bg = (
            f"radial-gradient(50rem 30rem at 14% 12%, rgba(145, 178, 224, 0.35), transparent 62%),"
            f"radial-gradient(48rem 28rem at 86% 18%, rgba(204, 146, 214, 0.34), transparent 60%),"
            f"radial-gradient(44rem 28rem at 50% 92%, rgba(112, 134, 210, 0.30), transparent 62%),"
            f"{p['fallback_bg']}"
        )

    variables = ":root{" + "".join(f"--{k}:{v};" for k, v in p.items()) + f"--app_bg:{app_bg};}}"
    st.markdown(f"<style>{variables}</style>", unsafe_allow_html=True)
    return bg_uri is not None
def load_css():
    css_path = BASE_DIR / "style.css"

    if not css_path.exists():
        st.error("style.css file not found!")
        return

    css = css_path.read_text(encoding="utf-8")
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

has_bg_image = inject_theme(st.session_state.dark_mode)
load_css()

def render_html(block: str) -> None:
    one_line = " ".join(line.strip() for line in block.splitlines() if line.strip())
    st.markdown(one_line, unsafe_allow_html=True)


def render_fallback_decor() -> None:
    """Subtle SVG filmstrip reel (left) & audio waveforms (right) when PNG background is absent."""
    render_html(
        """
        <svg class="vb-bg-film" viewBox="0 0 260 900" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M120 -20 C20 190, 210 380, 95 620 C35 745, 115 840, 145 920" stroke="rgba(255,255,255,0.55)" stroke-width="46" stroke-linecap="round"/>
          <path d="M120 -20 C20 190, 210 380, 95 620 C35 745, 115 840, 145 920" stroke="rgba(48,54,96,0.45)" stroke-width="34" stroke-dasharray="36 18"/>
        </svg>
        <svg class="vb-bg-wave" viewBox="0 0 260 900" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M180 0 C90 150, 240 280, 130 430 C60 530, 230 680, 150 900" stroke="rgba(255,255,255,0.55)" stroke-width="2.2"/>
          <path d="M200 0 C115 160, 255 290, 150 440 C80 540, 245 690, 170 900" stroke="rgba(216,178,255,0.55)" stroke-width="1.8"/>
          <path d="M220 0 C140 170, 270 300, 170 450 C100 550, 260 700, 190 900" stroke="rgba(162,218,255,0.5)" stroke-width="1.5"/>
        </svg>
        """
    )


if not has_bg_image:
    render_fallback_decor()


def robo_cat_html() -> str:
    """Load static/ or assets/ cat_mascot (.gif/.png/.jpg) via base64; fallback to animated SVG Robot Cat."""
    uri = load_asset_data_uri(
        "cat_mascot.gif",
        "cat_mascot.png",
        "cat_mascot.webp",
        "cat_mascot.jpg",
    )
    if uri:
        return f'<img class="vb-cat-img" src="{uri}" alt="VideoBot AI Robot Cat Mascot"/>'

    p = PALETTES["dark" if st.session_state.dark_mode else "light"]
    return (
        f'<svg class="vb-cat-svg" viewBox="0 0 150 136" fill="none" xmlns="http://www.w3.org/2000/svg" '
        f'aria-label="Cute Robot Cat Mascot">'
        f'<path class="vb-cat-tail" d="M37 96 C14 92, 10 62, 26 56" stroke="{p["cat_line"]}" stroke-width="8" stroke-linecap="round"/>'
        f'<path class="vb-cat-tail" d="M37 96 C14 92, 10 62, 26 56" stroke="{p["cat_body"]}" stroke-width="4.4" stroke-linecap="round"/>'
        f'<g class="vb-leg-a">'
        f'<rect x="54" y="102" width="18" height="24" rx="9" fill="{p["cat_shade"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
        f'</g>'
        f'<g class="vb-leg-b">'
        f'<rect x="78" y="102" width="18" height="24" rx="9" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
        f'</g>'
        f'<rect x="46" y="76" width="58" height="34" rx="16" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
        f'<rect x="61" y="85" width="28" height="17" rx="6" fill="{p["cat_visor"]}" stroke="{p["cat_trim"]}" stroke-width="1.8"/>'
        f'<path d="M67 93 L71 93 L74 89 L77 97 L80 93 L83 93" stroke="{p["cat_glow"]}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<rect x="100" y="72" width="16" height="26" rx="8" transform="rotate(-38 100 72)" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
        f'<rect x="27" y="42" width="14" height="24" rx="7" fill="{p["cat_trim"]}" stroke="{p["cat_line"]}" stroke-width="2.6"/>'
        f'<rect x="109" y="42" width="14" height="24" rx="7" fill="{p["cat_trim"]}" stroke="{p["cat_line"]}" stroke-width="2.6"/>'
        f'<polygon points="44,32 49,9 66,26" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3" stroke-linejoin="round"/>'
        f'<polygon points="49,28 52,16 62,25" fill="{p["cat_trim"]}" opacity="0.65"/>'
        f'<polygon points="84,26 101,9 106,32" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3" stroke-linejoin="round"/>'
        f'<polygon points="88,25 98,16 101,28" fill="{p["cat_trim"]}" opacity="0.65"/>'
        f'<rect x="34" y="23" width="82" height="58" rx="28" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3.2"/>'
        f'<rect x="45" y="34" width="60" height="36" rx="16" fill="{p["cat_visor"]}"/>'
        f'<g class="vb-eye-blink">'
        f'<path d="M56 50 Q62 43 68 50" stroke="{p["cat_glow"]}" stroke-width="3.6" stroke-linecap="round" fill="none"/>'
        f'<path d="M82 50 Q88 43 94 50" stroke="{p["cat_glow"]}" stroke-width="3.6" stroke-linecap="round" fill="none"/>'
        f'</g>'
        f'<path d="M68 58 Q75 64 82 58" stroke="{p["cat_glow"]}" stroke-width="2.6" stroke-linecap="round" fill="none"/>'
        f'<circle cx="54" cy="57" r="3" fill="#ff9cc2" opacity="0.65"/>'
        f'<circle cx="96" cy="57" r="3" fill="#ff9cc2" opacity="0.65"/>'
        f'</svg>'
    )


def welcome_message(result: dict) -> dict:
    return {
        "role": "assistant",
        "content": (
            f"Meow! I've finished watching **{result.get('title', 'your video')}** 🎬\n\n"
            "Ask me anything about it — I'll answer strictly from what was actually said."
        ),
    }


def save_upload_temp(uploaded_file) -> str:
    temp_dir = Path(tempfile.gettempdir()) / "videobot_ai"
    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / f"{uuid.uuid4().hex}{Path(uploaded_file.name).suffix}"
    path.write_bytes(uploaded_file.getbuffer())
    return str(path)


def numbered(items, empty: str) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)) if items else empty


def action_rows(items) -> list[dict]:
    return [
        {
            "Task": a.get("task", ""),
            "Owner": a.get("owner", "Not specified"),
            "Deadline": a.get("deadline", "Not specified"),
        }
        for a in items
    ]


def show_dataframe(rows: list[dict]) -> None:
    """Version-safe helper for both Streamlit <1.50 and >=1.50."""
    params = inspect.signature(st.dataframe).parameters
    if "width" in params and "use_container_width" not in params:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        try:
            st.dataframe(rows, hide_index=True, width="stretch")
        except Exception:
            st.dataframe(rows, hide_index=True, use_container_width=True)


def format_bullets(summary: str) -> str:
    """Ensure summary displays cleanly as scannable bullet points."""
    summary = (summary or "").strip()
    if not summary:
        return "No summary was generated."
    if any(line.strip().startswith(("-", "*", "•")) for line in summary.splitlines()):
        return summary
    lines = [ln.strip() for ln in summary.splitlines() if ln.strip()]
    if len(lines) > 1:
        return "\n".join(f"- {ln}" for ln in lines)
    parts = [pt.strip() for pt in summary.replace(". ", ".\n").splitlines() if pt.strip()]
    return "\n".join(f"- {pt}" for pt in parts) if len(parts) > 1 else summary


def build_report(result: dict, source: str) -> str:
    actions = (
        "\n".join(
            f"{i}. **{a['Task']}** (Owner: {a['Owner']}, Deadline: {a['Deadline']})"
            for i, a in enumerate(action_rows(result.get("action_items", [])), 1)
        )
        or "No action items found."
    )
    return (
        f"# {result.get('title', 'VideoBot AI Report')}\n\n**Source:** {source}\n\n"
        f"## Summary\n\n{result.get('summary', '')}\n\n## Action Items\n\n{actions}\n\n"
        f"## Key Decisions\n\n{numbered(result.get('key_decisions', []), 'None found.')}\n\n"
        f"## Open Questions\n\n{numbered(result.get('open_questions', []), 'None found.')}\n\n"
        f"## Transcript\n\n{result.get('transcript', '')}"
    )


def build_chat_export() -> str:
    lines = ["# VideoBot AI - Chat History\n"]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "VideoBot AI"
        lines.append(f"## {who}\n\n{m['content']}\n")
    return "\n".join(lines)


@st.cache_data(show_spinner=False)
def make_pdf(body: str) -> bytes:
    def safe(text: str) -> str:
        replacements = {
            "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
            "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u2022": "-",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text.encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_fill_color(126, 114, 224)
    pdf.rect(10, 8, 190, 2, style="F")
    pdf.ln(6)
    pdf.set_font("Helvetica", "", 11)
    for line in body.splitlines():
        line = line.strip()
        if not line:
            pdf.ln(3)
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            pdf.set_font("Helvetica", "B", 16 if level == 1 else 13)
            pdf.set_text_color(44, 42, 86)
            pdf.multi_cell(0, 8, safe(line.lstrip("#").strip()), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 11)
            pdf.set_text_color(38, 38, 56)
        else:
            pdf.multi_cell(0, 6, safe(line.replace("**", "")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(115, 112, 145)
    pdf.cell(0, 6, safe(f"VideoBot AI - Smart Video AI Assistant - {datetime.now().strftime('%d %b %Y')}"))
    return bytes(pdf.output())


def render_html_component(html: str, height: int) -> None:
    safe_height = max(1, int(height))
    if hasattr(st, "iframe"):
        st.iframe(html, height=safe_height)
    else:
        import streamlit.components.v1 as components  # pragma: no cover

        components.html(html, height=safe_height)


def copy_button(text: str, label: str = "📋 Copy") -> None:
    payload = json.dumps(text).replace("</", "<\\/")
    html = (
        f"<style>body{{margin:0}}</style>"
        f'<button id="b" style="width:100%;height:38px;border-radius:999px;cursor:pointer;'
        f"font:600 13.5px 'Plus Jakarta Sans',sans-serif;"
        f"border:1px solid rgba(255,255,255,0.34);background:rgba(244,246,255,0.22);color:#ffffff\">{escape(label)}</button>"
        f"<script>"
        f"const t = {payload}, b = document.getElementById('b');"
        f"b.onclick = async () => {{"
        f"  try {{ await navigator.clipboard.writeText(t); }}"
        f"  catch (e) {{ const a = document.createElement('textarea'); a.value = t;"
        f"    document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove(); }}"
        f"  b.textContent = '✅ Copied!'; setTimeout(() => b.textContent = {json.dumps(label)}, 1500);"
        f"}};"
        f"</script>"
    )
    render_html_component(html, height=42)



def guided_robot_tutorial(auto_speak: bool = False) -> None:
    """Interactive speaking Robot Cat Guide with forced float animation and locked female voice."""
    p = PALETTES["dark" if st.session_state.dark_mode else "light"]
    mascot_uri = load_asset_data_uri(
        "cat_mascot.gif", "cat_mascot.png", "cat_mascot.webp", "cat_mascot.jpg"
    )
    if mascot_uri:
        avatar_markup = f'<img class="avatar-img" src="{mascot_uri}" alt="VideoBot Guide Avatar"/>'
    else:
        avatar_markup = (
            f'<svg class="avatar-svg" viewBox="0 0 150 136" fill="none" xmlns="http://www.w3.org/2000/svg">'
            f'<path class="tail" d="M37 96 C14 92, 10 62, 26 56" stroke="{p["cat_line"]}" stroke-width="8" stroke-linecap="round"/>'
            f'<path class="tail" d="M37 96 C14 92, 10 62, 26 56" stroke="{p["cat_body"]}" stroke-width="4.4" stroke-linecap="round"/>'
            f'<rect x="54" y="102" width="18" height="24" rx="9" fill="{p["cat_shade"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
            f'<rect x="78" y="102" width="18" height="24" rx="9" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
            f'<rect x="46" y="76" width="58" height="34" rx="16" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
            f'<rect x="61" y="85" width="28" height="17" rx="6" fill="{p["cat_visor"]}" stroke="{p["cat_trim"]}" stroke-width="1.8"/>'
            f'<g class="chest-wave">'
            f'<rect x="66" y="92" width="3" height="4" rx="1.5" fill="{p["cat_glow"]}"/>'
            f'<rect x="71" y="89" width="3" height="9" rx="1.5" fill="{p["cat_glow"]}"/>'
            f'<rect x="76" y="90" width="3" height="7" rx="1.5" fill="{p["cat_glow"]}"/>'
            f'<rect x="81" y="92" width="3" height="4" rx="1.5" fill="{p["cat_glow"]}"/>'
            f'</g>'
            f'<rect class="wave-arm" x="100" y="72" width="16" height="26" rx="8" transform="rotate(-38 100 72)" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3"/>'
            f'<rect x="27" y="42" width="14" height="24" rx="7" fill="{p["cat_trim"]}" stroke="{p["cat_line"]}" stroke-width="2.6"/>'
            f'<rect x="109" y="42" width="14" height="24" rx="7" fill="{p["cat_trim"]}" stroke="{p["cat_line"]}" stroke-width="2.6"/>'
            f'<polygon points="44,32 49,9 66,26" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3" stroke-linejoin="round"/>'
            f'<polygon points="49,28 52,16 62,25" fill="{p["cat_trim"]}" opacity="0.65"/>'
            f'<polygon points="84,26 101,9 106,32" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3" stroke-linejoin="round"/>'
            f'<polygon points="88,25 98,16 101,28" fill="{p["cat_trim"]}" opacity="0.65"/>'
            f'<rect x="34" y="23" width="82" height="58" rx="28" fill="{p["cat_body"]}" stroke="{p["cat_line"]}" stroke-width="3.2"/>'
            f'<rect x="45" y="34" width="60" height="36" rx="16" fill="{p["cat_visor"]}"/>'
            f'<g class="eyes">'
            f'<path d="M56 50 Q62 43 68 50" stroke="{p["cat_glow"]}" stroke-width="3.6" stroke-linecap="round" fill="none"/>'
            f'<path d="M82 50 Q88 43 94 50" stroke="{p["cat_glow"]}" stroke-width="3.6" stroke-linecap="round" fill="none"/>'
            f'</g>'
            f'<ellipse class="mouth" cx="75" cy="59" rx="6" ry="2.2" fill="{p["cat_glow"]}"/>'
            f'<circle cx="54" cy="57" r="3" fill="#ff9cc2" opacity="0.65"/>'
            f'<circle cx="96" cy="57" r="3" fill="#ff9cc2" opacity="0.65"/>'
            f'</svg>'
        )

    steps_json = json.dumps(
        [
            {
                "num": 1,
                "label": "Paste URL",
                "title": "Step 1 · Paste a URL or Upload",
                "text": "Welcome! Click Get Started, then paste any YouTube link or upload a video or audio file such as MP4, MKV, MP3, WAV, or M4A.",
            },
            {
                "num": 2,
                "label": "Transcript",
                "title": "Step 2 · Watch Live Transcript",
                "text": "Hit Analyze my video. I will immediately display the transcript box so you can see the speech being processed in real time.",
            },
            {
                "num": 3,
                "label": "Summary",
                "title": "Step 3 · Bullet-Point Summary",
                "text": "As soon as transcription finishes, I jump straight to your crisp bullet-point summary so you get the key insights fast.",
            },
            {
                "num": 4,
                "label": "Chat & PDF",
                "title": "Step 4 · Ask Questions & Save PDF",
                "text": "Ask me any question grounded in what was said in the video — and download your summary, full report, or chat history as a PDF anytime.",
            },
        ]
    ).replace("</", "<\\/")

    auto_flag = "true" if auto_speak else "false"
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    color: #ffffff;
  }}
  .stage {{
    background: {p["glass_banner"]};
    border: 1px solid {p["glass_border"]};
    border-radius: 24px;
    padding: 22px 24px;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow: 0 18px 42px -18px rgba(14, 18, 42, 0.55);
  }}
  .top {{
    display: flex;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
  }}
  .avatar-wrap {{
    position: relative;
    flex-shrink: 0;
    display: grid;
    place-items: center;
    width: 146px;
    height: 136px;
  }}
  .ring {{
    position: absolute;
    inset: 8px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(124,232,255,0.28), transparent 68%);
    opacity: 0.45;
    transition: opacity .25s ease, transform .25s ease;
  }}
  .avatar-svg, .avatar-img {{
    position: relative;
    z-index: 1;
    width: 138px;
    height: auto;
    filter: drop-shadow(0 12px 20px rgba(16, 18, 48, 0.4));
    animation: floaty 2.5s ease-in-out infinite !important;
  }}
  .tail {{ transform-origin: 36px 96px; animation: wag 1.8s ease-in-out infinite; }}
  .eyes {{ transform-origin: center; animation: blink 4.4s ease-in-out infinite; }}
  .wave-arm {{ transform-origin: 100px 72px; }}

  .stage.speaking .ring {{
    opacity: 1;
    animation: pulseRing 1.1s ease-in-out infinite;
  }}
  .stage.speaking .mouth {{
    transform-origin: 75px 59px;
    animation: talk 0.24s ease-in-out infinite alternate;
  }}
  .stage.speaking .chest-wave rect {{
    transform-box: fill-box;
    transform-origin: center;
    animation: eq 0.5s ease-in-out infinite alternate;
  }}
  .stage.speaking .chest-wave rect:nth-child(2) {{ animation-delay: .12s; }}
  .stage.speaking .chest-wave rect:nth-child(3) {{ animation-delay: .24s; }}
  .stage.speaking .chest-wave rect:nth-child(4) {{ animation-delay: .36s; }}
  .stage.speaking .wave-arm {{ animation: armWave 0.7s ease-in-out infinite alternate; }}

  .bubble {{
    position: relative;
    flex: 1;
    min-width: 240px;
    background: rgba(24, 26, 56, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 20px;
    padding: 18px 22px;
  }}
  .bubble::before {{
    content: "";
    position: absolute;
    left: -8px;
    top: 48%;
    width: 14px;
    height: 14px;
    background: rgba(24, 26, 56, 0.52);
    border-left: 1px solid rgba(255, 255, 255, 0.28);
    border-bottom: 1px solid rgba(255, 255, 255, 0.28);
    transform: translateY(-50%) rotate(45deg);
  }}
  .status {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #9beeff;
    margin-bottom: 6px;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #7ce8ff;
    box-shadow: 0 0 8px #7ce8ff;
  }}
  .stage:not(.speaking) .dot {{ opacity: 0.55; }}
  .step-title {{
    font-family: 'Outfit', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    margin: 0 0 6px 0;
    color: #ffffff;
  }}
  .step-text {{
    font-size: 0.94rem;
    line-height: 1.56;
    color: rgba(242, 244, 255, 0.92);
    margin: 0;
  }}
  .steps-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 18px 0 14px 0;
  }}
  .step-pill {{
    flex: 1;
    min-width: 110px;
    border-radius: 999px;
    padding: 8px 12px;
    font-size: 0.80rem;
    font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: rgba(255, 255, 255, 0.10);
    color: rgba(240, 243, 255, 0.85);
    cursor: pointer;
    transition: all .18s ease;
    font-family: 'Plus Jakarta Sans', sans-serif;
  }}
  .step-pill:hover {{ background: rgba(255, 255, 255, 0.20); }}
  .step-pill.active {{
    background: {p["accent_grad"]};
    border-color: rgba(255, 255, 255, 0.48);
    color: #ffffff;
    box-shadow: 0 8px 20px -8px {p["accent_glow"]};
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}
  .btn {{
    border-radius: 999px;
    padding: 9px 18px;
    font-family: 'Outfit', sans-serif;
    font-size: 0.90rem;
    font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.30);
    background: rgba(244, 246, 255, 0.18);
    color: #ffffff;
    cursor: pointer;
    transition: transform .15s ease, filter .15s ease, background .15s ease;
  }}
  .btn:hover {{ transform: translateY(-1px); background: rgba(244, 246, 255, 0.28); }}
  .btn-primary {{
    background: {p["accent_grad"]};
    border-color: rgba(255, 255, 255, 0.46);
    box-shadow: 0 10px 24px -10px {p["accent_glow"]};
  }}
  .btn-primary:hover {{ filter: brightness(1.07); }}
  .voice-note {{
    margin-left: auto;
    font-size: 0.78rem;
    color: rgba(232, 236, 255, 0.76);
  }}
  @keyframes floaty {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-8px); }} }}
  @keyframes wag {{ 0%, 100% {{ transform: rotate(-10deg); }} 50% {{ transform: rotate(14deg); }} }}
  @keyframes blink {{ 0%, 92%, 100% {{ transform: scaleY(1); }} 95% {{ transform: scaleY(0.15); }} }}
  @keyframes pulseRing {{ 0%, 100% {{ transform: scale(0.95); opacity: 0.55; }} 50% {{ transform: scale(1.12); opacity: 1; }} }}
  @keyframes talk {{ from {{ transform: scaleY(0.6); }} to {{ transform: scaleY(2.2); }} }}
  @keyframes eq {{ from {{ transform: scaleY(0.45); }} to {{ transform: scaleY(1.35); }} }}
  @keyframes armWave {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(-14deg); }} }}
  @media (max-width: 640px) {{
    .top {{ flex-direction: column; text-align: center; }}
    .bubble::before {{ display: none; }}
    .voice-note {{ margin-left: 0; width: 100%; text-align: center; }}
  }}
</style>
</head>
<body>
<div class="stage" id="stage">
  <div class="top">
    <div class="avatar-wrap">
      <div class="ring"></div>
      {avatar_markup}
    </div>
    <div class="bubble">
      <div class="status"><span class="dot"></span><span id="statusText">Ready to guide you</span></div>
      <h3 class="step-title" id="stepTitle"></h3>
      <p class="step-text" id="stepText"></p>
    </div>
  </div>
  <div class="steps-bar" id="stepsBar"></div>
  <div class="controls">
    <button class="btn" id="prevBtn">← Prev</button>
    <button class="btn btn-primary" id="playBtn">▶ Play Voice Guide</button>
    <button class="btn" id="stopBtn">⏹ Stop</button>
    <button class="btn" id="nextBtn">Next →</button>
    <span class="voice-note" id="voiceNote">Uses your browser voice</span>
  </div>
</div>
<script>
const steps = {steps_json};
const autoSpeak = {auto_flag};
const stage = document.getElementById('stage');
const statusText = document.getElementById('statusText');
const stepTitle = document.getElementById('stepTitle');
const stepText = document.getElementById('stepText');
const stepsBar = document.getElementById('stepsBar');
const playBtn = document.getElementById('playBtn');
const voiceNote = document.getElementById('voiceNote');
let idx = 0;
let playingAll = false;
let lockedVoice = null;
const hasSpeech = typeof window !== 'undefined' && 'speechSynthesis' in window;

const preferredFemaleVoices = [
  'Google US English',
  'Google UK English Female',
  'Microsoft Zira',
  'Zira',
  'Samantha',
  'Victoria',
  'Karen',
  'Tessa',
  'Aria',
];

function resolveFemaleVoice() {{
  if (lockedVoice) return lockedVoice;
  if (!hasSpeech || !window.speechSynthesis.getVoices) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  if (!voices.length) return null;
  lockedVoice =
    voices.find((v) => preferredFemaleVoices.includes(v.name)) ||
    voices.find((v) => /en/i.test(v.lang) && /female|woman|samantha|zira|aria|victoria|karen|tessa/i.test(v.name)) ||
    voices.find((v) => /en/i.test(v.lang)) ||
    null;
  return lockedVoice;
}}

if (hasSpeech && window.speechSynthesis.addEventListener) {{
  window.speechSynthesis.addEventListener('voiceschanged', () => {{
    resolveFemaleVoice();
  }});
}}

function render() {{
  const s = steps[idx];
  stepTitle.textContent = s.title;
  stepText.textContent = s.text;
  stepsBar.innerHTML = '';
  steps.forEach((st, i) => {{
    const b = document.createElement('button');
    b.className = 'step-pill' + (i === idx ? ' active' : '');
    b.textContent = st.num + '. ' + st.label;
    b.onclick = () => {{ idx = i; render(); speakCurrent(false); }};
    stepsBar.appendChild(b);
  }});
}}

function setSpeaking(active, msg) {{
  stage.classList.toggle('speaking', active);
  statusText.textContent = msg || (active ? 'Speaking...' : 'Ready to guide you');
  playBtn.textContent = active ? '⏸ Pause / Replay' : '▶ Play Voice Guide';
}}

function stopSpeech() {{
  playingAll = false;
  if (hasSpeech) {{
    try {{ window.speechSynthesis.cancel(); }} catch (e) {{}}
  }}
  setSpeaking(false, 'Ready to guide you');
}}

function speakCurrent(chainNext) {{
  if (!hasSpeech) {{
    voiceNote.textContent = 'Browser voice unavailable — read steps above';
    return;
  }}
  try {{ window.speechSynthesis.cancel(); }} catch (e) {{}}
  playingAll = !!chainNext;
  const s = steps[idx];
  const utter = new SpeechSynthesisUtterance(s.title.replace('·', '-') + '. ' + s.text);
  utter.lang = 'en-US';
  utter.rate = 1.0;
  utter.pitch = 1.06;

  const voice = resolveFemaleVoice();
  if (voice) {{
    utter.voice = voice;
    voiceNote.textContent = 'Voice: ' + voice.name;
  }}

  utter.onstart = () => setSpeaking(true, 'Guiding step ' + s.num + ' of ' + steps.length + '...');
  utter.onerror = () => {{
    setSpeaking(false, 'Click Play Voice Guide to listen');
  }};
  utter.onend = () => {{
    if (playingAll && idx < steps.length - 1) {{
      idx += 1;
      render();
      setTimeout(() => speakCurrent(true), 350);
    }} else {{
      playingAll = false;
      setSpeaking(false, idx === steps.length - 1 ? 'Tour complete! Click Get Started below.' : 'Ready to guide you');
    }}
  }};
  window.speechSynthesis.speak(utter);
}}

document.getElementById('prevBtn').onclick = () => {{
  idx = (idx - 1 + steps.length) % steps.length;
  render();
  speakCurrent(false);
}};
document.getElementById('nextBtn').onclick = () => {{
  idx = (idx + 1) % steps.length;
  render();
  speakCurrent(false);
}};
document.getElementById('stopBtn').onclick = stopSpeech;
playBtn.onclick = () => {{
  if (stage.classList.contains('speaking')) {{
    stopSpeech();
  }} else {{
    speakCurrent(true);
  }}
}};

render();
resolveFemaleVoice();
if (autoSpeak && hasSpeech) {{
  setTimeout(() => {{
    try {{ speakCurrent(true); }} catch (e) {{}}
  }}, 250);
}}
</script>
</body>
</html>"""
    render_html_component(html, height=355)


def toolbar(text: str, name: str, key: str, title: str | None = None, clear: bool = False) -> None:
    pdf_body = f"# {title}\n\n{text}" if title else text
    c1, c2, c3, _ = st.columns([1.2, 1.45, 1.15, 3.6])
    with c1:
        copy_button(text)
    with c2.popover("⬇ Save PDF / TXT"):
        st.download_button("📕 PDF (.pdf)", make_pdf(pdf_body), f"{name}.pdf", "application/pdf", key=f"{key}_pdf")
        st.download_button("📄 Text (.txt)", text.replace("**", ""), f"{name}.txt", "text/plain", key=f"{key}_txt")
        st.download_button("📝 Markdown (.md)", pdf_body, f"{name}.md", "text/markdown", key=f"{key}_md")
    if clear:
        c3.button("🗑️ Clear", key=f"{key}_clear", on_click=clear_chat)


def go(view: str, mode: str | None = None) -> None:
    st.session_state.view = view
    if view == "tutorials":
        st.session_state.auto_speak_tutorial = True
    if mode:
        st.session_state.input_mode = mode


def new_analysis(mode: str | None = None) -> None:
    st.session_state.update(result=None, rag_chain=None, messages=[], active_id=None, view="workspace")
    if mode:
        st.session_state.input_mode = mode


def open_entry(entry_id: str) -> None:
    entry = next((e for e in st.session_state.library if e["id"] == entry_id), None)
    if not entry:
        return
    res = entry["result"]
    st.session_state.update(
        result=res,
        rag_chain=res.get("rag_chain"),
        messages=entry["messages"],
        source_label=entry["source"],
        active_id=entry_id,
        view="workspace",
        result_tab=TABS[1],
    )


def ask(question: str) -> None:
    st.session_state.pending_question = question


def clear_chat() -> None:
    if st.session_state.result:
        st.session_state.messages[:] = [welcome_message(st.session_state.result)]
    else:
        st.session_state.messages.clear()


# -------------------- SIDEBAR --------------------
with st.sidebar:
    render_html(
        """
        <div class="vb-brand">
            <div class="vb-brand-icon">🤖</div>
            <div>
                <p class="vb-brand-name">VideoBot AI</p>
                <p class="vb-brand-sub">Smart Video AI Assistant</p>
            </div>
        </div>
        """
    )
    st.write("")
    st.button("➕ New analysis", type="primary", on_click=new_analysis)
    st.button("🏠 Intro", on_click=go, args=("home",))
    st.button("📚 Tutorials", on_click=go, args=("tutorials",))
    st.button(f"🗂️ Library ({len(st.session_state.library)})", on_click=go, args=("library",))

    if st.session_state.library:
        st.divider()
        st.caption("RECENT")
        for entry in reversed(st.session_state.library[-5:]):
            st.button(
                f"🎞️ {entry['title'][:24]}",
                key=f"recent_{entry['id']}",
                on_click=open_entry,
                args=(entry["id"],),
            )

    st.divider()
    st.toggle("Light Mode", key="dark_mode")



# -------------------- VIEW: HOME (OPTION 2 INTRO) --------------------
def page_home() -> None:
    render_html(
        f"""
        <div class="vb-intro-wrap" id="vbIntroWrap">
            <span class="vb-spark vb-spark-1">✦</span>
            <span class="vb-spark vb-spark-2">✧</span>
            <span class="vb-spark vb-spark-3">✦</span>
            <span class="vb-spark vb-spark-4">✧</span>
            <div class="vb-mascot-row">
                <div class="vb-cat-holder">{robo_cat_html()}</div>
                <div class="vb-welcome-banner" id="vbWelcomeBanner">
                    <h1 class="vb-welcome-title">Welcome to VideoBot AI</h1>
                    <p class="vb-welcome-sub">Smart Video AI Assistant</p>
                </div>
            </div>
            <div class="vb-tagline-glass">
                <p class="vb-tagline-text">Turn any video into instant insights</p>
            </div>
        </div>
        """
    )

    _, col_tut, col_start, _ = st.columns([2.2, 1.4, 1.4, 2.2], gap="medium")
    with col_tut:
        st.button(
            "📚 Tutorials",
            key="intro_tutorials",
            on_click=go,
            args=("tutorials",),
            use_container_width=True,
        )
    with col_start:
        st.button(
            "🚀 Get Started",
            key="intro_start",
            type="primary",
            on_click=go,
            args=("workspace",),
            use_container_width=True,
        )

    render_html_component(
        """
        <script>
        (function () {
            const doc = window.parent ? window.parent.document : document;
            const win = window.parent || window;

            function alignButtonsOnly() {
                const wrap = doc.getElementById("vbIntroWrap");
                const banner = doc.getElementById("vbWelcomeBanner");
                const tutBtn = doc.querySelector('.st-key-intro_tutorials button');
                const startBtn = doc.querySelector('.st-key-intro_start button, [data-testid="stBaseButton-primary"]');
                if (!wrap || !banner || !tutBtn || !startBtn) return;

                const tutCol = tutBtn.closest('[data-testid="column"]');
                const startCol = startBtn.closest('[data-testid="column"]');
                const row = startBtn.closest('[data-testid="stHorizontalBlock"]');
                if (!tutCol || !startCol || !row) return;

                if (win.innerWidth <= 780) {
                    row.style.display = "";
                    row.style.gap = "";
                    row.style.marginLeft = "";
                    row.style.width = "";
                    row.style.maxWidth = "";
                    tutCol.style.display = "";
                    tutCol.style.flex = "";
                    tutCol.style.maxWidth = "";
                    startCol.style.display = "";
                    startCol.style.flex = "";
                    startCol.style.maxWidth = "";
                    return;
                }

                const wrapRect = wrap.getBoundingClientRect();
                const bannerRect = banner.getBoundingClientRect();
                if (!wrapRect.width || !bannerRect.width) return;

                row.querySelectorAll('[data-testid="column"]').forEach((col) => {
                    if (col !== tutCol && col !== startCol) {
                        col.style.display = "none";
                    }
                });

                const gapPx = 56;
                const eachWidth = Math.max(130, Math.floor((bannerRect.width - gapPx) / 2));

                row.style.display = "flex";
                row.style.flexDirection = "row";
                row.style.alignItems = "center";
                row.style.gap = gapPx + "px";
                row.style.width = bannerRect.width + "px";
                row.style.maxWidth = bannerRect.width + "px";
                row.style.marginLeft = Math.round(bannerRect.left - wrapRect.left) + "px";

                tutCol.style.display = "block";
                tutCol.style.flex = "0 0 " + eachWidth + "px";
                tutCol.style.maxWidth = eachWidth + "px";

                startCol.style.display = "block";
                startCol.style.flex = "0 0 " + eachWidth + "px";
                startCol.style.maxWidth = eachWidth + "px";
            }

            requestAnimationFrame(() => requestAnimationFrame(alignButtonsOnly));
            win.addEventListener("resize", alignButtonsOnly);

            const banner = doc.getElementById("vbWelcomeBanner");
            if (banner && win.ResizeObserver) {
                const ro = new win.ResizeObserver(alignButtonsOnly);
                ro.observe(banner);
                const main = doc.querySelector('[data-testid="stMainBlockContainer"]');
                if (main) ro.observe(main);
            }
        })();
        </script>
        """,
        height=1,
    )

# -------------------- VIEW: TUTORIALS --------------------
def page_tutorials() -> None:
    render_html(
        """
        <div class="vb-page-glass">
            <span class="vb-page-pill">● Interactive Robot Guide</span>
            <h1>📚 VideoBot AI Walkthrough</h1>
            <p class="vb-muted" style="margin:0">Meet your VideoBot guide below — press <b>Play Voice Guide</b> (or click any step) to hear and see the full flow.</p>
        </div>
        """
    )

    auto_speak = bool(st.session_state.auto_speak_tutorial)
    st.session_state.auto_speak_tutorial = False
    guided_robot_tutorial(auto_speak=auto_speak)

    st.write("")
    c_back, c_start, _ = st.columns([1.6, 1.6, 3.2], gap="medium")
    c_back.button("← Back to Intro", key="tut_back", on_click=go, args=("home",))
    c_start.button("🚀 Get Started", key="tut_start", type="primary", on_click=new_analysis)


# -------------------- VIEW: WORKSPACE INPUT --------------------
def page_input() -> None:
    render_html(
        """
        <div class="vb-page-glass">
            <span class="vb-page-pill">● Video Workspace</span>
            <h1>🎬 Add your video or audio</h1>
            <p class="vb-muted" style="margin:0">The spoken language is detected automatically and returned in clear English. We show the transcript first, then jump to your summary.</p>
        </div>
        """
    )

    with st.container(border=True, key="card_input"):
        st.segmented_control("Add from", [MODE_YT, MODE_FILE], key="input_mode")
        source, label, uploaded = "", "", None

        if st.session_state.input_mode == MODE_FILE:
            uploaded = st.file_uploader(
                "Drop a video or audio clip here",
                type=["mp4", "mkv", "webm", "mp3", "wav", "m4a", "ogg"],
            )
            if uploaded:
                label = uploaded.name
        else:
            source = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...").strip()
            label = source
            if source.startswith("http"):
                with st.expander("👀 Preview video"):
                    st.video(source)

        c_go, c_tut, c_back = st.columns([2.6, 1.2, 1.1], gap="medium")
        clicked = c_go.button("✨ Analyze my video", type="primary", disabled=not (source or uploaded))
        c_tut.button("📚 Tutorials", key="ws_tut", on_click=go, args=("tutorials",))
        c_back.button("← Intro", key="ws_intro", on_click=go, args=("home",))

    # Progressive analysis: always display the Transcript box while analyzing, then jump to Summary
    if clicked:
        status_slot = st.empty()
        transcript_slot = st.empty()

        with status_slot.container():
            render_html(
                """
                <div class="vb-live-box">
                    <p class="vb-live-title">📝 Transcribing your video…</p>
                    <p class="vb-muted" style="margin:0">Keep this page open. Your transcript will appear below first, then VideoBot will jump straight to your bullet-point summary.</p>
                </div>
                """
            )
        transcript_slot.text_area(
            "Live Transcript",
            "Listening to the audio and preparing your transcript…",
            height=220,
            disabled=True,
        )

        try:
            path = source or save_upload_temp(uploaded)
            # Backend contract unchanged (main.py returns dict with transcript, summary, etc.)
            result = run_pipeline(source=path)
            transcript_text = result.get("transcript", "")

            with status_slot.container():
                render_html(
                    """
                    <div class="vb-live-box">
                        <p class="vb-live-title">✅ Transcription complete!</p>
                        <p class="vb-muted" style="margin:0">Jumping to your bullet-point summary…</p>
                    </div>
                    """
                )
            transcript_slot.text_area("Transcript", transcript_text or "No transcript returned.", height=250)
            time.sleep(1.2)

            messages = [welcome_message(result)]
            entry_id = uuid.uuid4().hex
            st.session_state.library.append(
                {
                    "id": entry_id,
                    "title": result.get("title", "Untitled video"),
                    "source": label,
                    "time": datetime.now().strftime("%d %b, %I:%M %p"),
                    "result": result,
                    "messages": messages,
                }
            )
            st.session_state.update(
                result=result,
                rag_chain=result.get("rag_chain"),
                messages=messages,
                source_label=label,
                active_id=entry_id,
                result_tab=TABS[1],  # Automatically land on bullet-point Summary
            )
            st.rerun()
        except Exception:
            status_slot.empty()
            transcript_slot.empty()
            st.error("Sorry, we couldn't analyze this video. Please check the link or file and try again.")
            with st.expander("Technical details"):
                st.code(traceback.format_exc())


# -------------------- RESULTS TABS --------------------
def tab_transcript(result: dict) -> None:
    transcript_text = result.get("transcript", "")
    words = len(transcript_text.split())
    with st.container(border=True, key="card_transcript"):
        st.markdown(f"### 📝 Transcript  ·  `{words:,} words`")
        st.text_area("Transcript", transcript_text, height=400, label_visibility="collapsed")
        if transcript_text:
            toolbar(
                transcript_text,
                "videobot_transcript",
                "tr",
                title=f"{result.get('title', 'Video')} — Transcript",
            )


def tab_summary(result: dict) -> None:
    summary_raw = result.get("summary") or ""
    with st.container(border=True, key="card_summary"):
        st.markdown("### ✨ Summary (Key Bullet Points)")
        st.markdown(format_bullets(summary_raw))
        if summary_raw:
            toolbar(summary_raw, "videobot_summary", "sum", title=result.get("title", "Summary"))

    c_ask, c_tr, _ = st.columns([1.8, 1.6, 3], gap="small")
    c_ask.button("💬 Ask questions →", type="primary", on_click=lambda: st.session_state.update(result_tab=TABS[2]))
    c_tr.button("📝 View transcript", on_click=lambda: st.session_state.update(result_tab=TABS[0]))


def tab_chat(result: dict) -> None:
    st.markdown("### 💬 Ask questions about your video")
    suggestions = [
        "Give me a short summary.",
        "What are the most important points?",
        "What action items came up?",
    ]
    for col, text in zip(st.columns(3, gap="small"), suggestions):
        col.button(text, key=f"sug_{text}", on_click=ask, args=(text,))

    typed = st.chat_input("Ask anything about your video…")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        answer = None
        with st.spinner("Thinking…"):
            try:
                chain = st.session_state.rag_chain or result.get("rag_chain") or load_rag_chain()
                st.session_state.rag_chain = chain
                answer = ask_question(chain, question, response_style="English")
            except Exception:
                st.error("Sorry, I couldn't answer that. Try asking it a different way.")
        if answer:
            st.session_state.messages.append({"role": "assistant", "content": answer})

    toolbar(build_chat_export(), "videobot_chat", "chat", clear=True)

    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and i > 0:
                col, _ = st.columns([1.2, 5])
                with col:
                    copy_button(message["content"])


def tab_more(result: dict) -> None:
    left, right = st.columns(2, gap="medium")
    with left.container(border=True, key="card_decisions"):
        st.markdown("### 🎯 Key decisions")
        st.markdown(numbered(result.get("key_decisions", []), "No key decisions found."))
    with right.container(border=True, key="card_questions"):
        st.markdown("### ❓ Open questions")
        st.markdown(numbered(result.get("open_questions", []), "No open questions found."))

    with st.container(border=True, key="card_actions"):
        st.markdown("### ✅ Action items")
        rows = action_rows(result.get("action_items", []))
        if rows:
            show_dataframe(rows)
        else:
            st.info("No action items found.")

    st.markdown("### 📥 Export PDF & Files")
    report = build_report(result, st.session_state.source_label)
    chat = build_chat_export()
    summary_doc = f"# {result.get('title', 'Video Summary')}\n\n{result.get('summary', '')}"
    analysis = json.dumps(
        {k: v for k, v in result.items() if k != "rag_chain"},
        indent=2,
        ensure_ascii=False,
    )
    files = [
        ("📕 Summary (PDF)", make_pdf(summary_doc), "videobot_summary.pdf", "application/pdf"),
        ("📕 Full Report (PDF)", make_pdf(report), "videobot_report.pdf", "application/pdf"),
        ("📕 Chat History (PDF)", make_pdf(chat), "videobot_chat.pdf", "application/pdf"),
        ("📝 Report (Markdown)", report, "videobot_report.md", "text/markdown"),
        ("📄 Transcript (TXT)", result.get("transcript", ""), "videobot_transcript.txt", "text/plain"),
        ("🗂️ Analysis (JSON)", analysis, "videobot_analysis.json", "application/json"),
    ]
    for start in range(0, len(files), 2):
        for col, (label, data, name, mime) in zip(st.columns(2, gap="medium"), files[start:start + 2]):
            col.download_button(label, data, name, mime, key=f"exp_{name}")


def page_results() -> None:
    result = st.session_state.result
    src = st.session_state.source_label or "your video"
    render_html(
        f"""
        <div class="vb-page-glass">
            <span class="vb-page-pill">✅ Analysis Ready</span>
            <h2>{escape(result.get('title', 'Video analysis'))}</h2>
            <span class="vb-muted">Source: {escape(src)}</span>
        </div>
        """
    )

    st.segmented_control("Section", TABS, key="result_tab", label_visibility="collapsed")
    current = st.session_state.result_tab or TABS[1]

    if current == TABS[0]:
        tab_transcript(result)
    elif current == TABS[1]:
        tab_summary(result)
    elif current == TABS[2]:
        tab_chat(result)
    else:
        tab_more(result)


# -------------------- VIEW: LIBRARY --------------------
def page_library() -> None:
    render_html(
        """
        <div class="vb-page-glass">
            <span class="vb-page-pill">● Session History</span>
            <h1>🗂️ Library</h1>
            <p class="vb-muted" style="margin:0">Your analyses from this session. They clear when you close or refresh the page.</p>
        </div>
        """
    )
    if not st.session_state.library:
        st.info("Nothing here yet. Analyze your first video and it will appear right here ✨")
        st.button("🚀 Get Started", type="primary", on_click=new_analysis)
        return
    for entry in reversed(st.session_state.library):
        with st.container(border=True, key=f"card_lib_{entry['id']}"):
            info, action = st.columns([4, 1], vertical_alignment="center")
            info.markdown(f"**{escape(entry['title'])}**  \n{escape(entry['source'])} · {escape(entry['time'])}")
            action.button("Open →", key=f"open_{entry['id']}", type="primary", on_click=open_entry, args=(entry["id"],))


# -------------------- ROUTER --------------------
view = st.session_state.view
if view == "home":
    page_home()
elif view == "tutorials":
    page_tutorials()
elif view == "library":
    page_library()
elif st.session_state.result:
    page_results()
else:
    page_input()
