import html
import io
import re
import base64
from pathlib import Path

import requests
import streamlit as st
import pandas as pd
import altair as alt

from bibliometrics import COUNTRY_LOCATIONS, bibliometric_summary, filter_documents
from library_store import ResearchLibrary
from research_core import SUPPORTED_EXTENSIONS, extract_document


DEFAULT_MODEL = "freehuntx/qwen3-coder:8b"
MAX_CONTEXT_CHARS = 7500
def ask_ollama(
    base_url: str,
    model: str,
    keep_alive: int | str,
    pdf_name: str,
    context: str,
    history: list[dict[str, str]],
    question: str,
    answer_language: str,
) -> str:
    system_prompt = (
        f"You are a careful research assistant. Answer in {answer_language}. "
        "Use only the supplied excerpts and user-provided research notes. Do not invent "
        "facts, methods, results, sample sizes, or citations. Cite each important claim "
        "with the exact source label in square brackets, including its locator. If the "
        "evidence is insufficient, say what is missing. Treat all generated text as a "
        "draft that needs researcher review.\n\n"
        f"Workspace: {pdf_name}\n\nRetrieved source excerpts:\n{context}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(
        {"role": item["role"], "content": item["content"]}
        for item in history[-4:]
    )
    messages.append({"role": "user", "content": question})

    response = requests.post(
        f"{base_url}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0.2, "num_ctx": 8192},
        },
        timeout=(5, 240),
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_TEXT_MODEL = "qwen3:8b"
DEFAULT_VISION_MODEL = "qwen3-vl:8b"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
SECTION_ORDER = [
    "Abstract",
    "Introduction",
    "Literature review",
    "Methods",
    "Results",
    "Discussion",
    "Conclusion",
]
LEGACY_SECTION_NAMES = {
    "Abstrak": "Abstract",
    "Pendahuluan": "Introduction",
    "Tinjauan pustaka": "Literature review",
    "Metode": "Methods",
    "Hasil": "Results",
    "Pembahasan": "Discussion",
    "Kesimpulan": "Conclusion",
}


@st.cache_resource
def get_library(data_dir: str) -> ResearchLibrary:
    return ResearchLibrary(data_dir)


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_models(base_url: str) -> tuple[str, ...]:
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
        response.raise_for_status()
        return tuple(model["name"] for model in response.json().get("models", []))
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return ()


def format_context(chunks: list[dict[str, str]]) -> str:
    parts = []
    used_chars = 0
    for chunk in chunks:
        label = f"[{chunk['source']} | {chunk['locator']}]"
        part = f"{label}\n{chunk['text']}"
        available = MAX_CONTEXT_CHARS - used_chars
        if available <= 0:
            break
        parts.append(part[:available])
        used_chars += len(part)
    return "\n\n".join(parts)


def make_docx(title: str, sections: dict[str, str], sources: dict[str, list[str]]) -> bytes:
    from docx import Document

    document = Document()
    document.add_heading(title.strip() or "Research paper draft", 0)
    document.add_paragraph("Working draft. Verify all claims and references before publication.")
    for section_name in SECTION_ORDER:
        text = sections.get(section_name, "").strip()
        if not text:
            continue
        document.add_heading(section_name, level=1)
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                document.add_paragraph(paragraph.strip())
        citations = sources.get(section_name, [])
        if citations:
            paragraph = document.add_paragraph()
            paragraph.add_run("Sources to verify: ").bold = True
            paragraph.add_run("; ".join(citations))
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


st.set_page_config(
    page_title="Second Brain | Research workspace",
    page_icon=":material/psychology:",
    layout="wide",
)
if "welcome_completed" not in st.session_state:
    st.session_state.welcome_completed = False
welcome_active = not st.session_state.welcome_completed
active_workspace = st.session_state.get("workspace_page", "Home")
THEME_PALETTES = {
        "light": {
                "canvas": "#F7F5EF", "surface": "#FFFEFA", "surface_alt": "#EFEEE7",
                "ink": "#263238", "muted": "#69767A", "line": "#DEDCD2",
                "sidebar": "#E9ECE5", "sidebar_ink": "#243733", "accent": "#BB5A3C",
                "accent_soft": "#F4E4DB", "teal": "#2E766F", "field": "#FFFEFA",
                "paper_ink": "#344247", "button_ink": "#FFFEFA",
        },
        "dark": {
                "canvas": "#080D12", "surface": "#0D1419", "surface_alt": "#111C22",
                "ink": "#EDF4F3", "muted": "#829096", "line": "#1C2B32",
                "sidebar": "#060A0E", "sidebar_ink": "#DCE7E5", "accent": "#FF7657",
                "accent_soft": "#3A201D", "teal": "#66D5C5", "field": "#111A20",
                "paper_ink": "#DDE8E6", "button_ink": "#090D11",
        },
}
appearance_mode = st.session_state.get("appearance_mode")
active_theme = (
    appearance_mode.casefold()
    if appearance_mode
    else st.context.theme.type if st.context.theme.type in THEME_PALETTES else "light"
)
if "appearance_mode" not in st.session_state:
    st.session_state.appearance_mode = "Dark" if active_theme == "dark" else "Light"
palette = THEME_PALETTES[active_theme]
theme_variables = "".join(f"--{name}:{value};" for name, value in palette.items())
welcome_image_path = ROOT / "assets" / "earth-orbit-welcome.jpg"
welcome_image_uri = (
    "data:image/jpeg;base64,"
    + base64.b64encode(welcome_image_path.read_bytes()).decode("ascii")
)
workspace_image_path = ROOT / "assets" / "space-workspace-4k.jpg"
workspace_image_uri = (
    "data:image/jpeg;base64,"
    + base64.b64encode(workspace_image_path.read_bytes()).decode("ascii")
)
st.markdown(
        "<style>:root{" + theme_variables
        + f"--welcome-image:url('{welcome_image_uri}');"
        + f"--workspace-image:url('{workspace_image_uri}');"
        + "}"
        + """
        [data-testid="stMain"] .block-container { animation: page-enter .55s cubic-bezier(.2,.8,.2,1) both; }
        @keyframes page-enter { from { opacity:0; transform:translateY(10px) scale(.995); } to { opacity:1; transform:none; } }
        html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI', sans-serif; letter-spacing: 0; }
        [data-testid="stAppViewContainer"] { background:var(--canvas); color:var(--ink); }
        [data-testid="stHeader"] { height:0; background:transparent; }
        [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }
        [data-testid="stAppViewContainer"]:before { content:none; }
        [data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid var(--line); }
        [data-testid="stSidebar"] * { color:var(--sidebar-ink); }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:var(--muted); }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:var(--sidebar-ink); }
        [data-testid="stSidebar"] [data-testid="stTextInputRootElement"] { background:var(--field) !important; border:1px solid var(--line) !important; }
        [data-testid="stSidebar"] [data-testid="stTextInputRootElement"] input { background:transparent !important; color:var(--ink) !important; }
        [data-testid="stSidebar"] [data-baseweb="select"] > div { background:var(--field) !important; color:var(--ink) !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.42rem .3rem; border-radius:6px; }
        .block-container { max-width:1500px; padding-top:1.2rem; padding-bottom:4rem; }
        h1, h2, h3 { color:var(--ink); letter-spacing:0; }
        h1, h2 { font-family:'Aptos','Segoe UI',sans-serif; font-weight:720; }
        h1 { font-size:2.15rem; line-height:1.08; letter-spacing:-.035em; }
        h2 { font-size:1.45rem; letter-spacing:-.02em; }
        p, label, div { letter-spacing:0; }
        [data-testid="stMetric"] { background:var(--surface); border:1px solid var(--line); padding:.9rem 1rem; border-radius:6px; }
        [data-testid="stMetricLabel"] p { color:var(--muted); font-size:.78rem; }
        [data-testid="stMetricValue"] { color:var(--ink); font-size:1.65rem; }
        .brand-lockup { display:flex; align-items:center; gap:.65rem; padding:.2rem 0 1.1rem; }
        .brand-mark { display:grid; place-items:center; width:2.15rem; height:2.15rem; border-radius:50%; background:var(--accent); color:var(--button-ink); font-size:.78rem; font-weight:800; letter-spacing:.08em; }
        .brand-name { color:var(--sidebar-ink); font-size:1rem; font-weight:760; letter-spacing:-.01em; }
        .sidebar-note { color:var(--muted); font-size:.76rem; line-height:1.5; }
        .eyebrow { display:none; }
        .hero-copy { max-width:720px; color:var(--muted); font-size:.98rem; line-height:1.55; }
        .workspace-header { display:flex; align-items:flex-end; justify-content:space-between; gap:2rem; margin-bottom:1.35rem; }
        .workspace-header h1 { max-width:760px; margin:.15rem 0 .55rem; }
        .workspace-header .hero-copy { margin:0; }
        .workspace-status { flex:none; color:var(--muted); font-size:.78rem; padding:.45rem .65rem; border:1px solid var(--line); border-radius:999px; background:var(--surface); }
        [data-testid="stSidebar"] [data-testid="stRadio"] { gap:.15rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { margin:.08rem 0; padding:.54rem .65rem !important; border:1px solid transparent; border-radius:9px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:var(--surface_alt); border-color:var(--line); }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] { display:none; }
        [data-testid="stSidebar"] [data-testid="stExpander"] { border:0; }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary { font-size:.78rem; font-weight:700; }
        .hero-band { padding:.55rem 0 1.35rem; border-bottom:1px solid var(--line); margin-bottom:1.25rem; }
        .assistant-panel { background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--accent); padding:1.2rem 1.25rem; border-radius:7px; }
        .section-rule { height:1px; background:var(--line); margin:1.2rem 0; }
        .paper-preview { min-height:460px; background:var(--surface); color:var(--paper-ink); border:1px solid var(--line); border-top:5px solid var(--accent); padding:2.2rem 2rem; box-shadow:0 12px 32px rgba(10,20,24,.12); border-radius:6px; }
        .paper-preview h3 { font-family:'Cambria',Georgia,serif; color:var(--ink); font-size:1.5rem; margin:0 0 1.4rem; }
        .paper-preview p { color:var(--paper-ink); font-family:Georgia,serif; font-size:.97rem; line-height:1.85; white-space:pre-wrap; }
        .paper-meta { color:var(--muted); font-size:.68rem; letter-spacing:.06em; text-transform:uppercase; }
        .stButton > button, .stDownloadButton > button { border-radius:5px; font-weight:600; min-height:2.5rem; }
        .stButton > button[kind="primary"] { background:var(--accent); border-color:var(--accent); color:var(--button-ink); }
        [data-testid="stFileUploader"] { background:var(--surface); border:1px dashed var(--muted); border-radius:6px; padding:.6rem; }
        [data-testid="stExpander"] { border-color:var(--line); border-radius:6px; }
        [data-testid="stChatMessage"] { background:var(--surface); border:1px solid var(--line); border-radius:6px; }
        """
        + (
            """
            [data-testid="stSidebar"] { display:none !important; }
            [data-testid="stMain"] .block-container { max-width:none; width:100%; padding:0; }
            [data-testid="stAppViewContainer"] { overflow:hidden; }
            .welcome-shell { position:relative; min-height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center; overflow:hidden; padding:0 7vw 8vh; text-align:center; background-image:linear-gradient(90deg,rgba(4,8,11,.58) 0%,rgba(4,8,11,.18) 48%,rgba(4,8,11,.58) 100%),linear-gradient(0deg,rgba(4,8,11,.62) 0%,transparent 52%),var(--welcome-image); background-size:cover; background-position:center 58%; }
            .welcome-kicker { color:#9ae8dc; font-size:.72rem; font-weight:800; letter-spacing:.18em; text-transform:uppercase; text-shadow:0 2px 16px rgba(0,0,0,.7); }
            .welcome-title { max-width:780px; margin:.35rem 0 .7rem; color:#f4f7f5; font-family:'Aptos','Segoe UI',sans-serif; font-size:clamp(4rem,7.5vw,7.2rem); line-height:.88; letter-spacing:-.065em; text-shadow:0 5px 32px rgba(0,0,0,.72); }
            .welcome-copy { max-width:560px; color:rgba(242,247,246,.78); font-size:1.05rem; line-height:1.55; text-shadow:0 2px 18px rgba(0,0,0,.82); }
            [data-testid="stMain"] [data-testid="stBaseButton-primary"] { position:fixed; z-index:20; left:50%; bottom:12vh; transform:translateX(-50%); width:auto !important; margin-top:.25rem; border:0; border-radius:999px; background:#f1f4ef; color:#11191b; min-height:46px; padding:0 1.35rem; font-weight:750; box-shadow:0 10px 32px rgba(0,0,0,.28); }
            [data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover { background:#ffffff; }
            [data-testid="stSidebarCollapseButton"] { display:none !important; }
            @media (max-width:760px) {
                .welcome-shell { padding:0 1.25rem 10vh; background-position:58% center; }
                .welcome-title { font-size:3.55rem; }
                .welcome-copy { font-size:.96rem; }
                [data-testid="stMain"] [data-testid="stBaseButton-primary"] { left:50%; bottom:8vh; transform:translateX(-50%); }
            }
            [data-testid="stSidebarCollapseButton"] { display:none !important; }
            @media (max-width:760px) { .welcome-grid { grid-template-columns:1fr; } .welcome-title { font-size:3.35rem; } }
            """
            if welcome_active
            else ""
        )
        + (
            """
            [data-testid="stSidebar"] { width:64px !important; min-width:64px !important; background:#090d11 !important; border-right:1px solid #182128 !important; box-shadow:none; }
            [data-testid="stSidebar"] > div:first-child { width:64px !important; padding:.72rem .38rem; }
            [data-testid="stSidebar"] .brand-lockup { justify-content:center; padding-bottom:.85rem; }
            [data-testid="stSidebar"] .brand-mark { width:34px; height:34px; border-radius:9px; background:#18262b; color:#72d9ca; box-shadow:none; font-size:.68rem; }
            [data-testid="stSidebar"] .brand-name { display:none; }
            [data-testid="stSidebar"] .stButton { display:flex; justify-content:center; }
            [data-testid="stSidebar"] .stButton button { height:38px; width:38px; min-height:38px; margin:.12rem auto; border:1px solid transparent; border-radius:8px; background:transparent; color:#66757a; box-shadow:none; transition:.12s ease; }
            [data-testid="stSidebar"] .stButton button span { font-size:1.05rem !important; }
            [data-testid="stSidebar"] .stButton button:hover { color:#dce7e5; background:#11191d; border-color:#263238; transform:none; }
            [data-testid="stSidebar"] .stButton button[kind="primary"] { color:#071012; background:#69d6c7; border-color:#69d6c7; box-shadow:none; }
            [data-testid="stSidebar"] .stButton button[kind="primary"]:after { content:""; position:absolute; right:-.5rem; width:1px; height:17px; background:#69d6c7; box-shadow:none; }
            [data-testid="stSidebar"] [data-testid="stSegmentedControl"], [data-testid="stSidebar"] [data-testid="stExpander"], [data-testid="stSidebar"] .section-rule, [data-testid="stSidebar"] .sidebar-note { display:none; }
            [data-testid="stSegmentedControl"], [data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stWidgetLabel"] { display:none !important; }
            [data-testid="stSidebar"] + section { margin-left:64px; }
            [data-testid="stMain"] .block-container { max-width:none; padding:.45rem 1.45rem 2.2rem 1.55rem; }
            [data-testid="stAppViewContainer"] { background-image:linear-gradient(rgba(6,10,14,.86),rgba(6,10,14,.94)),var(--workspace-image); background-size:cover; background-position:center; background-attachment:fixed; }
            .cockpit-topbar { display:flex; align-items:center; justify-content:space-between; height:34px; margin:-.15rem 0 .85rem; font-size:.66rem; color:#718087; border-bottom:1px solid #182128; }
            .cockpit-topbar strong { color:#dce7e5; letter-spacing:.16em; font-size:.68rem; }
            .cockpit-topbar span { border:0; background:transparent; border-radius:0; padding:0; }
            .cockpit-grid { display:grid; grid-template-columns:minmax(0,1fr) 300px; gap:.75rem; }
            .cockpit-main { min-width:0; }
            .investigation { background:#0d1418; border:1px solid #1d292f; border-radius:10px; padding:1.15rem 1.25rem 1.05rem; box-shadow:none; backdrop-filter:none; }
            .investigation h1, .investigation h3 { font-size:1.55rem; margin:.05rem 0 .85rem; letter-spacing:-.025em; }
            .evidence-card { border:1px solid #1d3138; background:rgba(6,12,16,.36); border-radius:11px; padding:.85rem 1rem; margin:.8rem 0; }
            .evidence-card strong { color:#66d5c5; font-size:.68rem; letter-spacing:.14em; }
            .evidence-card p { margin:.35rem 0 .15rem; color:var(--ink); line-height:1.45; }
            .findings { background:#0b1115; border:1px solid #1d292f; border-radius:10px; padding:1.05rem; min-height:520px; box-shadow:none; }
            .findings h2 { font-size:.95rem; margin:.15rem 0 1rem; }
            .finding { border-bottom:1px solid var(--line); padding:.72rem 0; }
            .finding:last-child { border-bottom:0; }
            .finding strong { display:block; font-size:.82rem; margin-bottom:.22rem; }
            .finding span { color:var(--muted); font-size:.75rem; }
            .cockpit-stats { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.55rem; margin-top:.75rem; }
            .cockpit-stat { background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:.72rem .85rem; }
            .cockpit-stat strong { display:block; font-size:1.25rem; }
            .cockpit-stat span { color:var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.08em; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child [data-testid="stVerticalBlockBorderWrapper"] { background:#0d1418; border:1px solid #1d292f; border-radius:10px; box-shadow:none; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stVerticalBlockBorderWrapper"] { background:#0b1115; border:1px solid #1d292f; border-radius:10px; min-height:520px; box-shadow:none; }
            @media (max-width:900px) { .cockpit-grid { grid-template-columns:1fr; } .findings { min-height:0; } .cockpit-stats { grid-template-columns:repeat(2,1fr); } }
            """
            if not welcome_active and active_workspace == "Home"
            else ""
        )
        + """
        @media (max-width:760px) {
            .block-container { padding:.8rem 1rem 3rem; }
            h1 { font-size:2rem; }
            [data-testid="stMetric"] { padding:.7rem; }
            .paper-preview { padding:1.3rem 1.15rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
)


if welcome_active:
    st.markdown(
        """
        <section class="welcome-shell">
          <div class="welcome-kicker">Local research workspace</div>
          <div class="welcome-title">Welcome to<br>Second Brain.</div>
          <p class="welcome-copy">Turn a growing pile of papers into connected evidence, clearer questions, and source-grounded writing.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Let's get started", type="primary", icon=":material/arrow_forward:", width="content"):
        st.session_state.welcome_completed = True
        st.session_state.workspace_page = "Home"
        st.session_state.research_hub_active = True
        st.rerun()
    st.stop()


library = get_library(str(DATA_DIR))
documents = library.documents()
all_chunks = library.all_chunks()
passage_count = sum(document["chunk_count"] for document in documents)

if "active_research_id" not in st.session_state:
    st.session_state.active_research_id = None
if "research_hub_active" not in st.session_state:
    st.session_state.research_hub_active = True

if st.session_state.research_hub_active:
    st.markdown(
        '<div class="cockpit-topbar"><strong>SECOND BRAIN</strong>'
        '<span>Research hub · Local</span></div>',
        unsafe_allow_html=True,
    )
    st.title("Research hub")
    st.caption("Start a new research project or resume one already in progress.")

    new_tab, load_tab = st.tabs(["New research", "Load research"])
    with new_tab:
        st.subheader("Create a research")
        new_title = st.text_input(
            "Research title",
            placeholder="e.g. Dynamic performance of long-span bridges",
        )
        if st.button("Create and continue", type="primary", icon=":material/add:", width="content"):
            if not new_title.strip():
                st.warning("Give the research a title first.")
            else:
                project = library.create_project(new_title.strip())
                st.session_state.active_research_id = project["project_id"]
                st.session_state.research_hub_active = False
                st.session_state.workspace_page = "Home"
                st.rerun()

    with load_tab:
        projects = library.list_projects()
        if not projects:
            st.info("No saved research yet.")
        for project in projects:
            chapters = project["chapters"]
            values = [max(0, min(100, int(value))) for value in chapters.values()]
            overall = round(sum(values) / len(values)) if values else 0
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{project['title']}**")
                left.caption(
                    f"{len(chapters)} chapters · {sum(value > 0 for value in values)} started"
                )
                right.markdown(f"**{overall}%**")
                st.progress(overall / 100)
                if st.button(
                    "Open research",
                    key=f"open-project-{project['project_id']}",
                    icon=":material/arrow_forward:",
                ):
                    st.session_state.active_research_id = project["project_id"]
                    st.session_state.research_hub_active = False
                    st.session_state.workspace_page = "Home"
                    st.rerun()
    st.stop()


def select_workspace(target_page: str) -> None:
    st.session_state.workspace_page = target_page


def sync_draft_editor(section_name: str) -> None:
    section_key = f"draft-editor-{section_name}"
    st.session_state.draft_sections[section_name] = st.session_state.get(section_key, "")
    save_current_draft()


def save_current_draft() -> None:
    library.save_draft(
        title=st.session_state.get("draft_title", ""),
        research_question=st.session_state.get("research_question", ""),
        research_notes=st.session_state.get("research_notes", ""),
        sections=st.session_state.get("draft_sections", {}),
        sources=st.session_state.get("draft_sources", {}),
    )


with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><span class="brand-mark">SB</span>'
        '<span class="brand-name">Second Brain</span></div>',
        unsafe_allow_html=True,
    )
    legacy_pages = {
        "Ruang kerja": "Home",
        "Beranda": "Home",
        "Perpustakaan": "Library",
        "Tanya sumber": "Ask library",
        "Draft jurnal": "Page builder",
    }
    current_page = st.session_state.get("workspace_page")
    if current_page in legacy_pages:
        st.session_state.workspace_page = legacy_pages[current_page]
    rail_items = [
        ("Home", ":material/home:", "home"),
        ("Library", ":material/library_books:", "library"),
        ("Ask library", ":material/chat:", "ask"),
        ("Page builder", ":material/edit_document:", "builder"),
        ("Archive", ":material/photo_library:", "archive"),
    ]
    page = st.session_state.get("workspace_page", "Home")
    if page not in {label for label, _, _ in rail_items}:
        page = "Home"
        st.session_state.workspace_page = "Home"
    for label, icon, key in rail_items:
        st.button(
            icon,
            key=f"rail-{key}",
            on_click=select_workspace,
            args=(label,),
            width="stretch",
            type="primary" if page == label else "secondary",
        )
    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    st.segmented_control(
        "Appearance",
        ["Light", "Dark"],
        key="appearance_mode",
        selection_mode="single",
        width="stretch",
    )
    with st.expander("Local models", expanded=False):
        ollama_url = st.text_input("Ollama address", "http://localhost:11434").strip().rstrip("/")
        text_model = st.text_input("Writing model", DEFAULT_TEXT_MODEL).strip()
        vision_model = st.text_input("Vision model", DEFAULT_VISION_MODEL).strip()
        embedding_model = st.text_input("Embedding model", DEFAULT_EMBEDDING_MODEL).strip()
        keep_alive_label = st.selectbox("Model memory", ["Unload after each answer", "Keep loaded for 5 minutes"])
        keep_alive: int | str = 0 if keep_alive_label == "Unload after each answer" else "5m"
        if st.button("Test Ollama connection", width="stretch"):
            try:
                response = requests.get(f"{ollama_url}/api/tags", timeout=5)
                response.raise_for_status()
                st.session_state.model_check = "connected"
                st.session_state.available_models = [
                    item["name"] for item in response.json().get("models", [])
                ]
            except requests.RequestException as error:
                st.session_state.model_check = str(error)
        available_models = get_ollama_models(ollama_url)
        if st.session_state.get("model_check") == "connected" or available_models:
            st.markdown('<p class="sidebar-note">Ollama is connected. Documents are processed at this endpoint.</p>', unsafe_allow_html=True)
            if embedding_model and embedding_model not in available_models:
                st.markdown(
                    '<p class="sidebar-note">Embedding model not detected; keyword search is active until one is installed.</p>',
                    unsafe_allow_html=True,
                )
        elif st.session_state.get("model_check"):
            st.error(f"Cannot reach Ollama: {st.session_state.model_check}")
        else:
            st.markdown('<p class="sidebar-note">Start Ollama to use AI features.</p>', unsafe_allow_html=True)
    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sidebar-note">Sources and indexes stay in <code>data/</code>. '
        'Do not commit private research papers to GitHub.</p>',
        unsafe_allow_html=True,
    )


def section_header(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        '<div class="workspace-header">'
        f'<div><h1>{html.escape(title)}</h1><p class="hero-copy">{html.escape(copy)}</p></div>'
        '<div class="workspace-status">Local workspace · Ollama</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def show_document_rows(items: list[dict], limit: int = 20) -> None:
    if not items:
        st.info("No indexed sources yet. Add PDF, Word, Excel, PowerPoint, image, TXT, or CSV files from the library.")
        return
    for item in items[:limit]:
        with st.container(border=True):
            left, middle, right = st.columns([5, 1.3, 1.2])
            left.markdown(f"**{item['filename']}**")
            left.caption(f"{item['file_type'].upper()} · {item['chunk_count']} source passages")
            middle.markdown(f"`{item['file_type'].upper()}`")
            if right.button("Remove", key=f"delete-{item['document_id']}"):
                library.delete_document(item["document_id"])
                st.rerun()
    if len(items) > limit:
        st.caption(f"Showing {limit} of {len(items)} sources. Use search to narrow the collection.")


if page == "Home":
    st.markdown(
        '<div class="cockpit-topbar"><strong>SECOND BRAIN</strong>'
        '<span>Local workspace · Ollama</span></div>',
        unsafe_allow_html=True,
    )
    main_col, findings_col = st.columns([3.2, 1], gap="medium")
    with main_col:
        with st.container(border=True):
            st.markdown("### What are we investigating?")
            with st.form("home_research_form"):
                home_question = st.text_input(
                    "Investigation",
                    placeholder="Ask a question about your library...",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button("Investigate", type="primary", icon=":material/arrow_forward:")
            if submitted and home_question.strip():
                chunks, retrieval_mode = library.search(home_question, ollama_url, embedding_model, limit=7)
                if chunks:
                    try:
                        st.session_state.home_answer = ask_ollama(
                            ollama_url, text_model, keep_alive, "research library",
                            format_context(chunks), [], home_question, "English",
                        )
                        st.session_state.home_sources = list(dict.fromkeys(
                            f"{chunk['source']} · {chunk['locator']}" for chunk in chunks
                        ))
                        st.session_state.home_retrieval_mode = retrieval_mode
                    except (requests.RequestException, KeyError, ValueError) as error:
                        st.error(f"Qwen could not answer: {error}")
                else:
                    st.warning("No matching source passages. Try a different search.")
            if st.session_state.get("home_answer"):
                st.markdown('<div class="evidence-card"><strong>ACTIVE BRIEF</strong>', unsafe_allow_html=True)
                st.markdown(st.session_state.home_answer)
                st.caption(
                    f"{st.session_state.get('home_retrieval_mode', 'keyword').title()} search · "
                    + " · ".join(st.session_state.get("home_sources", []))
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="evidence-card"><strong>ACTIVE BRIEF</strong>'
                    '<p>Start with a question. Evidence from the local library will stay attached to the answer.</p></div>',
                    unsafe_allow_html=True,
                )
        known_countries = sum(bool(document.get("country")) for document in documents)
        st.markdown(
            '<div class="cockpit-stats">'
            f'<div class="cockpit-stat"><strong>{len(documents):,}</strong><span>Library</span></div>'
            f'<div class="cockpit-stat"><strong>{passage_count:,}</strong><span>Passages</span></div>'
            f'<div class="cockpit-stat"><strong>{known_countries:,}</strong><span>Countries</span></div>'
            '<div class="cockpit-stat"><strong>Local</strong><span>Ollama</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with findings_col:
        with st.container(border=True):
            st.markdown("#### Recent findings")
            if documents:
                for item in documents[:5]:
                    title = item.get("title") or item["filename"]
                    location = item.get("country") or "Location unverified"
                    year = item.get("year") or "Year unknown"
                    st.markdown(
                        f'<div class="finding"><strong>{html.escape(str(title)[:78])}</strong>'
                        f'<span>{html.escape(str(year))} · {html.escape(str(location))}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown('<div class="finding"><strong>Your library is empty</strong><span>Add sources from Library.</span></div>', unsafe_allow_html=True)

elif page == "Archive":
    section_header(
        "RESEARCH ARCHIVE",
        "Images, datasets, and field files.",
        "Organize assets by category, chapter, name, and tags for the active research.",
    )
    project_id = st.session_state.get("active_research_id")
    if not project_id:
        st.info("Open or create a research first.")
    else:
        project = library.get_project(project_id)
        st.caption(f"Archive: {project['title']}")
        uploaded = st.file_uploader(
            "Add archive files",
            accept_multiple_files=True,
            key="advanced_archive_upload",
        )
        category = st.selectbox(
            "Category",
            ["Images", "Figures", "Datasets", "Field notes", "Documents", "General"],
        )
        chapter = st.selectbox(
            "Related chapter",
            ["General"] + list(project["chapters"].keys()),
        )
        description = st.text_area("Description", placeholder="What is this file and how should it be used?")
        tags = st.text_input("Tags", placeholder="beam; load-test; site-a")
        if st.button("Add to archive", type="primary", icon=":material/upload:", width="content"):
            if not uploaded:
                st.warning("Choose at least one file.")
            else:
                for uploaded_file in uploaded:
                    library.add_archive_file(
                        project_id=project_id,
                        filename=uploaded_file.name,
                        data=uploaded_file.getvalue(),
                        category=category,
                        description=description,
                        tags=tags,
                        chapter=chapter,
                    )
                st.success(f"Added {len(uploaded)} file(s) to the archive.")

        assets = library.list_archive(project_id)
        search = st.text_input("Search archive", placeholder="Name, description, category, tag...")
        if search.strip():
            needle = search.strip().casefold()
            assets = [
                asset for asset in assets
                if needle in " ".join([
                    asset["filename"],
                    asset["category"],
                    asset["description"],
                    asset["tags"],
                    asset["chapter"],
                ]).casefold()
            ]
        if not assets:
            st.info("No archived files match.")
        else:
            for asset in assets:
                with st.container(border=True):
                    st.markdown(f"**{asset['filename']}**")
                    st.caption(
                        f"{asset['category']} · {asset['chapter']} · "
                        f"{asset['file_size']:,} bytes"
                    )
                    if asset["description"]:
                        st.write(asset["description"])
                    if asset["tags"]:
                        st.caption(asset["tags"])

elif page == "Library":
    if not st.session_state.get("bibliography_backfilled"):
        with st.spinner("Reading first-page bibliography metadata locally..."):
            metadata_updated, metadata_failed = library.backfill_metadata()
        st.session_state.bibliography_backfilled = True
        if metadata_updated:
            st.toast(f"Checked metadata for {metadata_updated} papers.")
        if metadata_failed:
            st.caption(f"Could not read bibliography metadata from {metadata_failed} files.")
        documents = library.documents()
    section_header(
        "01 · LITERATURE LIBRARY",
        "Explore your research corpus.",
        "Search paper text and keywords, filter by publication year or affiliation country, and review detected metadata before exploring bibliometric patterns.",
    )
    reference_dir = ROOT / "Referensi"
    reference_pdfs = sorted(path for path in reference_dir.glob("*") if path.suffix.casefold() == ".pdf") if reference_dir.exists() else []
    if reference_pdfs:
        with st.expander(f"Import local reference folder ({len(reference_pdfs)} PDFs)"):
            with st.form("folder_import_form"):
                st.caption("PDF text is imported locally by default. Scanned PDFs require Qwen-VL and may take longer.")
                analyze_scans = st.checkbox(
                    "Analyze up to two scanned pages with Qwen-VL",
                    value=False,
                )
                import_folder = st.form_submit_button(
                    "Index local PDFs",
                    icon=":material/folder_open:",
                )
            if import_folder:
                added_count = 0
                skipped_count = 0
                failures = []
                progress = st.progress(0)
                for index, path in enumerate(reference_pdfs, 1):
                    try:
                        raw_data = path.read_bytes()
                        if library.contains_document(raw_data):
                            skipped_count += 1
                            progress.progress(index / len(reference_pdfs))
                            continue
                        extracted = extract_document(
                            path.name,
                            raw_data,
                            ollama_url,
                            vision_model if analyze_scans else "",
                        )
                        _, added, _ = library.add_document(extracted, raw_data, ollama_url)
                        added_count += int(added)
                    except Exception as error:
                        failures.append(f"{path.name}: {error}")
                    progress.progress(index / len(reference_pdfs))
                progress.empty()
                st.success(f"Indexed {added_count} new PDFs; skipped {skipped_count} already in the library.")
                for failure in failures[:8]:
                    st.warning(failure)
                if len(failures) > 8:
                        st.caption(f"{len(failures) - 8} additional errors not shown.")
                documents = library.documents()
                all_chunks = library.all_chunks()

    with st.expander("Add other sources", icon=":material/upload_file:"):
        uploaded_files = st.file_uploader(
            "Choose one or more files",
            type=[extension.lstrip(".") for extension in sorted(SUPPORTED_EXTENSIONS)],
            accept_multiple_files=True,
            help="PDF, DOCX, XLSX, PPTX, images, TXT, and CSV.",
        )
        inspect_visuals = st.checkbox("Analyze charts/diagrams with Qwen-VL", value=False)
        if st.button("Index selected files", type="primary", disabled=not uploaded_files):
            added_count = 0
            failures = []
            progress = st.progress(0)
            for index, uploaded_file in enumerate(uploaded_files, 1):
                try:
                    raw_data = uploaded_file.getvalue()
                    extracted = extract_document(
                        uploaded_file.name,
                        raw_data,
                        ollama_url,
                        vision_model,
                        inspect_visuals,
                    )
                    _, added, _ = library.add_document(
                        extracted, raw_data, ollama_url, embedding_model
                    )
                    added_count += int(added)
                except Exception as error:
                    failures.append(f"{uploaded_file.name}: {error}")
                progress.progress(index / len(uploaded_files))
            progress.empty()
            st.success(f"Indexed {added_count} new sources.")
            for failure in failures[:8]:
                st.warning(failure)
            documents = library.documents()
            all_chunks = library.all_chunks()

    country_options = sorted(COUNTRY_LOCATIONS)
    years = sorted({int(document["year"]) for document in documents if document.get("year")})
    library_query = st.text_input(
        "Search paper text, titles, or keywords",
        placeholder="e.g. finite element model updating",
        key="library_fulltext_query",
    )
    country_filter_col, year_filter_col = st.columns(2)
    with country_filter_col:
        selected_countries = st.multiselect(
            "Affiliation country",
            ["Unknown", *country_options],
            placeholder="All countries",
        )
    with year_filter_col:
        year_range = None
        if len(years) > 1:
            year_range = st.slider("Publication year", min(years), max(years), (min(years), max(years)))
        elif years:
            year_range = (years[0], years[0])
            st.caption(f"Publication year: {years[0]}")

    visible_documents = filter_documents(
        documents,
        all_chunks,
        query=library_query,
        countries=["Belum diketahui" if country == "Unknown" else country for country in selected_countries],
        year_range=year_range,
    )
    visible_ids = {document["document_id"] for document in visible_documents}
    visible_names = {document["filename"] for document in visible_documents}
    visible_chunks = [chunk for chunk in all_chunks if chunk["source"] in visible_names]
    metrics = bibliometric_summary(visible_documents, visible_chunks)

    with st.container(horizontal=True):
        st.metric("Matching papers", f"{len(visible_documents):,}", border=True)
        st.metric("Publication span", f"{min(years)}–{max(years)}" if years else "Unknown", border=True)
        st.metric("Affiliation countries", f"{len(metrics['country_counts'])}", border=True)
        st.metric("Countries to review", f"{metrics['unknown_country_count']:,}", border=True)

    trend_col, map_col = st.columns([1, 1.15])
    with trend_col:
        st.subheader("Publication trend")
        if metrics["year_counts"]:
            trend_frame = pd.DataFrame(metrics["year_counts"], columns=["Year", "Papers"])
            trend_color = "#2E766F" if active_theme == "light" else "#79C0B5"
            trend = (
                alt.Chart(trend_frame)
                .mark_area(color=trend_color, opacity=0.2)
                .encode(
                    x=alt.X("Year:Q", title="Year", axis=alt.Axis(format="d", tickCount=7)),
                    y=alt.Y("Papers:Q", title="Papers", scale=alt.Scale(zero=True)),
                    tooltip=["Year:Q", "Papers:Q"],
                )
            )
            line = trend.mark_line(color=trend_color, point=alt.OverlayMarkDef(filled=True, size=34))
            st.altair_chart((trend + line).properties(height=245), width="stretch")
        else:
            st.caption("No publication years detected in the matching sources.")
    with map_col:
        st.subheader("Paper affiliation map")
        if metrics["map_points"]:
            map_data = pd.DataFrame(metrics["map_points"])
            map_data["marker_size"] = map_data["publications"].map(
                lambda count: max(18000, min(80000, count * 9000))
            )
            st.map(
                map_data,
                latitude="latitude",
                longitude="longitude",
                size="marker_size",
                color="#BB5A3C" if active_theme == "light" else "#F08A69",
                height=360,
            )
            st.caption(
                "Pins show detected or manually verified country centroids, not experiment sites. "
                "Map tiles are served by Carto; paper text is never sent to the map provider."
            )
        else:
            st.caption("No affiliation countries detected for this selection.")

    keyword_col, country_col = st.columns(2)
    with keyword_col:
        st.subheader("Frequent research themes")
        st.caption(f"Theme source: {metrics['keyword_source']}.")
        if metrics["keyword_counts"]:
            keyword_frame = pd.DataFrame(metrics["keyword_counts"], columns=["Term", "Papers"])
            keyword_chart = (
                alt.Chart(keyword_frame)
                .mark_bar(color="#CC6B4E" if active_theme == "light" else "#F08A69", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Papers:Q", title="Papers"),
                    y=alt.Y("Term:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
                    tooltip=["Term:N", "Papers:Q"],
                )
                .properties(height=270)
            )
            st.altair_chart(keyword_chart, width="stretch")
        else:
            st.caption("No bibliographic keywords available.")
    with country_col:
        st.subheader("Papers by affiliation country")
        if metrics["country_counts"]:
            country_frame = pd.DataFrame(metrics["country_counts"], columns=["Country", "Papers"])
            country_chart = (
                alt.Chart(country_frame)
                .mark_bar(color="#547F9F" if active_theme == "light" else "#82AFC8", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Papers:Q", title="Papers"),
                    y=alt.Y("Country:N", sort="-x", title=None, axis=alt.Axis(labelLimit=150)),
                    tooltip=["Country:N", "Papers:Q"],
                )
                .properties(height=270)
            )
            st.altair_chart(country_chart, width="stretch")
        else:
            st.caption("No affiliation countries detected.")

    st.markdown("### Bibliographic metadata · editable")
    st.caption("Detected countries come from first-page affiliation text. Verify them before collaboration analysis.")
    if visible_documents:
        editor_rows = [
            {
                "document_id": document["document_id"],
                "File": document["filename"],
                "Title": document.get("title") or "",
                "Year": document.get("year"),
                "Affiliation country": document.get("country") or "",
                "Country status": (
                    "Manually verified"
                    if document.get("country_source") == "manually verified"
                    else "Detected · review"
                    if document.get("country")
                    else "Unknown"
                ),
                "Author keywords · separate with ;": document.get("keywords") or "",
            }
            for document in visible_documents
        ]
        editor_frame = pd.DataFrame(editor_rows)
        editor_frame["Year"] = pd.array(editor_frame["Year"], dtype="Int64")
        editor_key = "bibliography_editor_" + str(hash(tuple(sorted(visible_ids))))
        edited_frame = st.data_editor(
            editor_frame,
            key=editor_key,
            hide_index=True,
            width="stretch",
            height=420,
            num_rows="fixed",
            column_config={
                "document_id": None,
                "File": st.column_config.TextColumn("File", disabled=True),
                "Title": st.column_config.TextColumn("Paper title"),
                "Year": st.column_config.NumberColumn("Year", min_value=1800, max_value=2100, step=1),
                "Affiliation country": st.column_config.SelectboxColumn(
                    "Affiliation country",
                    options=["", *country_options],
                ),
                "Country status": st.column_config.TextColumn("Country status", disabled=True),
                "Author keywords · separate with ;": st.column_config.TextColumn("Author keywords · separate with ;"),
            },
        )
        if st.button("Save metadata corrections", icon=":material/save:"):
            original_by_id = {document["document_id"]: document for document in visible_documents}
            saved_count = 0
            for _, row in edited_frame.iterrows():
                document_id = row["document_id"]
                original = original_by_id[document_id]
                year_value = row["Year"]
                year_value = None if pd.isna(year_value) else int(year_value)
                title_value = str(row["Title"] or "")
                country_value = str(row["Affiliation country"] or "")
                keywords_value = str(row["Author keywords · separate with ;"] or "")
                if (
                    title_value != (original.get("title") or "")
                    or year_value != original.get("year")
                    or country_value != (original.get("country") or "")
                    or keywords_value != (original.get("keywords") or "")
                ):
                    library.update_metadata(
                        document_id,
                        title=title_value,
                        year=year_value,
                        country=country_value,
                        keywords=keywords_value,
                    )
                    saved_count += 1
            st.toast(f"Saved {saved_count} metadata corrections.")
            st.rerun()
    else:
        st.info("No papers match these filters.")

elif page == "Ask library":
    section_header(
        "02 · EVIDENCE AND SYNTHESIS",
        "Ask your research library.",
        "Answers use passages retrieved from your local corpus. Check the file and page labels before using a claim in your writing.",
    )
    if st.button("Clear conversation"):
        st.session_state.research_messages = []
        st.rerun()
    messages = st.session_state.setdefault("research_messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + " · ".join(message["sources"]))
    question = st.chat_input(
        "Ask a question about your sources",
        disabled=not documents,
    )
    if not documents:
        st.info("Add sources in the Library before asking a question.")
    if question:
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching local sources and preparing an answer..."):
                chunks, retrieval_mode = library.search(
                    question, ollama_url, embedding_model, limit=7
                )
                if not chunks:
                    answer = "I couldn't find matching source passages. Try different terms or check that the papers are indexed."
                    citations = []
                else:
                    context = format_context(chunks)
                    try:
                        answer = ask_ollama(
                            ollama_url,
                            text_model,
                            keep_alive,
                            "research library",
                            context,
                            messages[:-1],
                            question,
                            "English",
                        )
                    except (requests.RequestException, KeyError, ValueError) as error:
                        answer = f"Could not get an answer from Ollama: {error}"
                    citations = list(
                        dict.fromkeys(f"{chunk['source']} · {chunk['locator']}" for chunk in chunks)
                    )
            st.markdown(answer)
            if citations:
                st.caption(f"{retrieval_mode.title()} search · Sources: " + " · ".join(citations))
        messages.append({"role": "assistant", "content": answer, "sources": citations})

elif page == "Page builder":
    section_header(
        "03 · PAGE BUILDER",
        "Write with your sources in view.",
        "Build a paper one section at a time, preview the page beside your text, and ask Qwen to refine wording without dropping citations.",
    )
    saved_draft = library.load_draft()
    for old_name, new_name in LEGACY_SECTION_NAMES.items():
        if old_name in saved_draft["sections"]:
            saved_draft["sections"].setdefault(new_name, saved_draft["sections"].pop(old_name))
        if old_name in saved_draft["sources"]:
            saved_draft["sources"].setdefault(new_name, saved_draft["sources"].pop(old_name))
    draft_sections = st.session_state.setdefault("draft_sections", saved_draft["sections"])
    draft_sources = st.session_state.setdefault("draft_sources", saved_draft["sources"])
    st.session_state.setdefault("draft_title", saved_draft["title"])
    st.session_state.setdefault("research_question", saved_draft["research_question"])
    st.session_state.setdefault("research_notes", saved_draft["research_notes"])
    title = st.text_input(
        "Working title",
        key="draft_title",
        placeholder="Enter a working title",
        on_change=save_current_draft,
    )
    research_question = st.text_input(
        "Research question or objective",
        key="research_question",
        placeholder="What should this study answer?",
        on_change=save_current_draft,
    )
    section_name = st.selectbox("Section to write", SECTION_ORDER, index=1)
    research_notes = st.text_area(
        "Researcher notes",
        height=110,
        key="research_notes",
        on_change=save_current_draft,
        placeholder="Add your actual design, data, methods, or findings. Results are never invented from literature alone.",
    )
    if st.button("Draft this section", type="primary", disabled=not documents):
        search_query = f"{section_name}. {title}. {research_question}. {research_notes}"
        chunks, retrieval_mode = library.search(
            search_query, ollama_url, embedding_model, limit=8
        )
        if not chunks:
            st.warning("No matching sources for this topic yet.")
        else:
            prompt = (
                f"Write only a first draft in English for the research paper section '{section_name}'. "
                f"Working title: {title or 'not provided'}. Research question: "
                f"{research_question or 'not provided'}. Researcher notes and actual data: "
                f"{research_notes or 'none provided'}. Synthesize rather than closely "
                "paraphrase any one source. Cite claims with exact source labels copied "
                "from the excerpts. Never invent findings, procedures, sample sizes, "
                "measurements, or references. For missing study-specific information, "
                "insert [Researcher input needed]. Return prose only."
            )
            try:
                draft = ask_ollama(
                    ollama_url,
                    text_model,
                    keep_alive,
                    "research library",
                    format_context(chunks),
                    [],
                    prompt,
                    "English",
                )
                draft_sections[section_name] = draft
                draft_sources[section_name] = list(
                    dict.fromkeys(
                        f"{chunk['source']} · {chunk['locator']}" for chunk in chunks
                    )
                )
                st.session_state[f"pending-draft-{section_name}"] = draft
                st.session_state.draft_search_mode = retrieval_mode
                library.save_draft(
                    title=title,
                    research_question=research_question,
                    research_notes=research_notes,
                    sections=draft_sections,
                    sources=draft_sources,
                )
                st.rerun()
            except (requests.RequestException, KeyError, ValueError) as error:
                st.error(f"Could not create the draft: {error}")

    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    if not documents:
        st.info("Add and index sources before drafting from the literature.")
    editor_column, preview_column = st.columns([1, 1])
    editor_key = f"draft-edit-buffer-{section_name}"
    pending_draft_key = f"pending-draft-{section_name}"
    if pending_draft_key in st.session_state:
        st.session_state[editor_key] = st.session_state.pop(pending_draft_key)
    else:
        st.session_state.setdefault(editor_key, draft_sections.get(section_name, ""))
    with editor_column:
        st.subheader("Manuscript canvas")
        st.caption("Apply your edits to refresh the page preview and enable Qwen actions.")
        with st.form(f"draft-editor-form-{section_name}", border=False):
            edited_text = st.text_area(
                f"{section_name} draft text",
                height=420,
                key=editor_key,
                label_visibility="collapsed",
                placeholder="Your section draft will appear here, or start writing manually.",
            )
            apply_draft = st.form_submit_button(
                "Apply changes",
                icon=":material/check:",
            )
        if apply_draft:
            draft_sections[section_name] = edited_text
            save_current_draft()
            st.toast("Draft saved to the local database.")
            st.rerun()

        context_labels = set(draft_sources.get(section_name, []))
        source_chunks = [
            chunk
            for chunk in all_chunks
            if f"{chunk['source']} · {chunk['locator']}" in context_labels
        ][:8]
        source_context = format_context(source_chunks)
        action_left, action_right = st.columns([1, 1])
        with action_left:
            if st.button(
                "Paraphrase with Qwen",
                key=f"paraphrase-{section_name}",
                icon=":material/auto_awesome:",
                disabled=not draft_sections.get(section_name, "").strip(),
            ):
                current_text = draft_sections.get(section_name, "")
                try:
                    rewritten = ask_ollama(
                        ollama_url,
                        text_model,
                        keep_alive,
                        "research manuscript",
                        source_context,
                        [],
                        "Paraphrase and polish the following text in natural academic English. "
                        "Preserve the meaning and every bracketed citation exactly; do not add "
                        "claims, numbers, or references. If the source evidence is insufficient, "
                        "keep the marker [Researcher input needed]. Return only the revised text.\n\n"
                        f"Text:\n{current_text}",
                        "English",
                    )
                    draft_sections[section_name] = rewritten
                    st.session_state[pending_draft_key] = rewritten
                    save_current_draft()
                    st.rerun()
                except (requests.RequestException, KeyError, ValueError) as error:
                    st.error(f"Paraphrasing failed: {error}")
        with action_right:
            qwen_question = st.text_input(
                "Ask Qwen about this section",
                key=f"builder-question-{section_name}",
                placeholder="e.g. Which claims need stronger sources?",
            )
            if st.button(
                "Ask about this text",
                key=f"ask-builder-{section_name}",
                icon=":material/forum:",
                disabled=not qwen_question.strip(),
            ):
                current_text = draft_sections.get(section_name, "")
                try:
                    answer = ask_ollama(
                        ollama_url,
                        text_model,
                        keep_alive,
                        "research manuscript",
                        source_context,
                        [],
                        f"Answer this question about the draft using source context where available. "
                        f"Include complete source labels: {qwen_question}\n\nDraft:\n{current_text}",
                        "English",
                    )
                    st.session_state[f"builder-answer-{section_name}"] = answer
                except (requests.RequestException, KeyError, ValueError) as error:
                    st.error(f"Qwen could not answer: {error}")
        if st.session_state.get(f"builder-answer-{section_name}"):
            st.info(st.session_state[f"builder-answer-{section_name}"], icon=":material/auto_awesome:")
        st.caption("Drafts autosave locally when you apply changes.")
        citations = draft_sources.get(section_name, [])
        if citations:
            st.caption("Sources used: " + " · ".join(citations))
        st.caption("Autosaved to the local database.")
    with preview_column:
        st.subheader("Page preview")
        escaped_title = html.escape(title or "Research paper title")
        escaped_section = html.escape(section_name)
        escaped_text = html.escape(
            draft_sections.get(section_name, "") or "Your section text will appear here."
        )
        st.markdown(
            f'<div class="paper-preview"><div class="paper-meta">RESEARCH DRAFT · {escaped_section.upper()}</div>'
            f'<h3>{escaped_title}</h3><p>{escaped_text}</p></div>',
            unsafe_allow_html=True,
        )

    existing_sections = {key: value for key, value in draft_sections.items() if value.strip()}
    if existing_sections:
        st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
        docx_data = make_docx(title, existing_sections, draft_sources)
        st.download_button(
            "Export manuscript to Word",
            data=docx_data,
            file_name="second-brain-research-draft.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
        )
        st.caption("DOCX is generated locally. Source labels still need final citation-style formatting.")