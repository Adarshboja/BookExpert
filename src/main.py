from __future__ import annotations

import html
import re

import streamlit as st

try:
    from .config import AppConfig, configure_logging
    from .ingest import DocumentIngestor, IngestionStats
    from .query import RAGPipeline, RAGAnswer
except ImportError:
    from config import AppConfig, configure_logging
    from ingest import DocumentIngestor, IngestionStats
    from query import RAGPipeline, RAGAnswer


configure_logging()
CONFIG = AppConfig.load()


def apply_theme(theme: str) -> None:
    dark = theme == "Dark"
    palette = {
        "bg": "#0f172a" if dark else "#f5f7fb",
        "surface": "#111827" if dark else "#ffffff",
        "surface_soft": "#182235" if dark else "#eef4fb",
        "border": "#334155" if dark else "#d8e0ea",
        "text": "#f8fafc" if dark else "#111827",
        "muted": "#cbd5e1" if dark else "#475569",
        "subtle": "#94a3b8" if dark else "#64748b",
        "accent": "#10b981",
        "accent_two": "#0ea5e9",
        "warning": "#f97316",
        "shadow": "0 18px 42px rgba(0,0,0,0.28)" if dark else "0 14px 34px rgba(15,23,42,0.10)",
        "input": "#0b1220" if dark else "#ffffff",
    }
    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {palette["bg"]};
            --surface: {palette["surface"]};
            --surface-soft: {palette["surface_soft"]};
            --border: {palette["border"]};
            --text: {palette["text"]};
            --muted: {palette["muted"]};
            --subtle: {palette["subtle"]};
            --accent: {palette["accent"]};
            --accent-two: {palette["accent_two"]};
            --warning: {palette["warning"]};
            --shadow: {palette["shadow"]};
            --input: {palette["input"]};
        }}
        .stApp {{
            background: var(--bg);
            color: var(--text);
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        .block-container {{
            padding-top: 1.7rem;
            padding-bottom: 2.2rem;
            max-width: 1480px;
        }}
        h1, h2, h3, p, label, span, div, textarea, input {{
            letter-spacing: 0;
        }}
        h1, h2, h3, p, label, span, div {{
            color: inherit;
        }}
        section[data-testid="stSidebar"] {{
            background: #111827;
            border-right: 1px solid #263244;
        }}
        section[data-testid="stSidebar"] * {{
            color: #f8fafc !important;
        }}
        section[data-testid="stSidebar"] .sidebar-caption {{
            color: #cbd5e1 !important;
            line-height: 1.45;
        }}
        .sidebar-row {{
            margin: 0.5rem 0;
            padding: 0.55rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }}
        .sidebar-label {{
            display: block;
            color: #cbd5e1 !important;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }}
        .sidebar-value {{
            display: block;
            color: #ffffff !important;
            font-size: 0.86rem;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }}
        .hero {{
            position: relative;
            overflow: hidden;
            padding: 1.75rem 1.9rem;
            border: 1px solid var(--border);
            border-radius: 8px;
            background:
                linear-gradient(135deg, rgba(16,185,129,0.14), rgba(14,165,233,0.12)),
                var(--surface);
            box-shadow: var(--shadow);
            margin-bottom: 0.4rem;
        }}
        .hero-content {{
            position: relative;
            z-index: 1;
        }}
        .eyebrow {{
            color: var(--accent-two);
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 0.7rem;
        }}
        .hero h1 {{
            color: var(--text);
            font-size: clamp(2.1rem, 4vw, 3.5rem);
            line-height: 1.02;
            margin: 0;
        }}
        .hero p {{
            color: var(--muted);
            max-width: 760px;
            font-size: 0.98rem;
            margin-top: 1rem;
        }}
        .metric-card, .glass-card {{
            border: 1px solid var(--border);
            border-radius: 8px;
            background: var(--surface);
            box-shadow: var(--shadow);
            padding: 0.95rem;
            transition: transform 180ms ease, border-color 180ms ease;
            min-height: 88px;
        }}
        .metric-card:hover, .glass-card:hover {{
            transform: translateY(-2px);
            border-color: var(--accent-two);
        }}
        .metric-label {{
            color: var(--subtle);
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            line-height: 1.25;
        }}
        .metric-value {{
            color: var(--text);
            font-size: 1rem;
            font-weight: 800;
            margin-top: 0.35rem;
            overflow-wrap: anywhere;
            line-height: 1.35;
        }}
        .metric-value.metric-number {{
            font-size: 1.55rem;
        }}
        .source-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            border-radius: 999px;
            padding: 0.35rem 0.7rem;
            margin: 0.15rem;
            background: rgba(56,189,248,0.14);
            border: 1px solid rgba(56,189,248,0.30);
            color: var(--text);
            font-size: 0.82rem;
        }}
        .status-ok {{ color: var(--accent); font-weight: 800; }}
        .status-warn {{ color: var(--warning); font-weight: 800; }}
        .answer-box {{
            border-left: 4px solid var(--accent);
            padding: 1rem 1.15rem;
            border-radius: 8px;
            background: var(--surface);
            box-shadow: var(--shadow);
            color: var(--text);
            line-height: 1.65;
        }}
        .answer-box ul {{
            margin: 0.55rem 0 0.2rem 1.2rem;
            padding-left: 0.4rem;
        }}
        .answer-box li {{
            margin: 0.35rem 0;
        }}
        .answer-box strong {{
            color: var(--text);
        }}
        .footer-bar {{
            margin-top: 2.4rem;
            border-top: 1px solid var(--border);
            padding: 1.1rem 0 0.2rem;
            color: var(--muted);
            display: grid;
            grid-template-columns: 1.2fr 1fr 1fr;
            gap: 1rem;
            align-items: start;
        }}
        .footer-title {{
            color: var(--text);
            font-weight: 800;
            margin-bottom: 0.25rem;
        }}
        .footer-bar a {{
            color: var(--accent-two);
            text-decoration: none;
        }}
        .footer-bar p {{
            margin: 0.15rem 0;
            color: var(--muted);
            font-size: 0.9rem;
        }}
        .stButton > button, .stDownloadButton > button {{
            border: 0;
            border-radius: 8px;
            background: linear-gradient(135deg, var(--accent), var(--accent-two));
            color: #06111f;
            font-weight: 800;
            min-height: 2.8rem;
            box-shadow: 0 10px 26px rgba(34, 197, 94, 0.22);
            transition: transform 150ms ease, filter 150ms ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            filter: brightness(1.05);
        }}
        div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {{
            border-radius: 8px;
            border: 1px solid var(--border) !important;
            background: var(--input) !important;
            color: var(--text) !important;
            caret-color: var(--accent-two);
        }}
        textarea::placeholder, input::placeholder {{
            color: var(--subtle) !important;
            opacity: 1 !important;
        }}
        div[data-testid="stFileUploader"] section {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 8px !important;
            color: var(--text) !important;
        }}
        div[data-testid="stFileUploader"] button {{
            color: var(--text) !important;
            background: var(--surface-soft) !important;
            border: 1px solid var(--border) !important;
        }}
        div[data-testid="stSlider"] * {{
            color: var(--text) !important;
        }}
        .block-container [data-testid="stMarkdownContainer"] p {{
            color: var(--muted);
        }}
        @media (max-width: 760px) {{
            .hero {{ padding: 1.35rem; }}
            .metric-value {{ font-size: 1.2rem; }}
            .footer-bar {{ grid-template-columns: 1fr; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("theme", "Dark")


def metric_card(label: str, value: str) -> None:
    number_class = " metric-number" if len(value) <= 3 and value.isdigit() else ""
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value{number_class}">{html.escape(value)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_sidebar(stats: dict[str, object]) -> None:
    with st.sidebar:
        st.markdown("## BookExpert")
        st.markdown("<p class='sidebar-caption'>Document intelligence with grounded citations</p>", unsafe_allow_html=True)
        light_mode = st.toggle("Light mode", value=st.session_state.theme == "Light")
        selected_theme = "Light" if light_mode else "Dark"
        if selected_theme != st.session_state.theme:
            st.session_state.theme = selected_theme
            st.rerun()
        st.divider()
        api_status = "Ready" if CONFIG.has_api_key else "Missing key"
        status_class = "status-ok" if CONFIG.has_api_key else "status-warn"
        st.markdown(
            f"""
            <div class="sidebar-row"><span class="sidebar-label">API status</span><span class="{status_class}">{api_status}</span></div>
            <div class="sidebar-row"><span class="sidebar-label">Collection</span><span class="sidebar-value">{html.escape(CONFIG.collection_name)}</span></div>
            <div class="sidebar-row"><span class="sidebar-label">Embedding</span><span class="sidebar-value">{html.escape(CONFIG.embedding_model)}</span></div>
            <div class="sidebar-row"><span class="sidebar-label">LLM</span><span class="sidebar-value">{html.escape(CONFIG.generation_model)}</span></div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("### Recent Questions")
        if st.session_state.history:
            for item in st.session_state.history[-5:][::-1]:
                st.caption(item["question"])
        else:
            st.caption("Ask a question to build session history.")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.history = []
            st.rerun()
        st.divider()
        st.caption(f"{stats['documents']} documents | {stats['chunks']} chunks")


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-content">
                <div class="eyebrow">AI Engineering Internship Assignment</div>
                <h1>BookExpert</h1>
                <p>Ask precise questions across PDFs and Word documents. The answer engine retrieves the most relevant chunks, grounds Gemini in those excerpts, and returns citations you can inspect.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def short_model_name(model_name: str) -> str:
    cleaned = model_name.replace("models/", "")
    labels = {
        "gemini-embedding-001": "Gemini embedding",
        "gemini-2.5-flash": "Gemini 2.5 Flash",
    }
    return labels.get(cleaned, cleaned)


def render_dashboard(stats: dict[str, object]) -> None:
    cols = st.columns(5)
    with cols[0]:
        metric_card("Documents Indexed", str(stats["documents"]))
    with cols[1]:
        metric_card("Total Chunks", str(stats["chunks"]))
    with cols[2]:
        metric_card("Collection", "Knowledge base")
    with cols[3]:
        metric_card("Embedding", short_model_name(CONFIG.embedding_model))
    with cols[4]:
        metric_card("LLM", short_model_name(CONFIG.generation_model))


def render_file_management() -> None:
    st.markdown("### Document Library")
    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("Index Data Folder", use_container_width=True):
            run_ingestion(lambda: DocumentIngestor(CONFIG).ingest_directory())
    with col_b:
        if st.button("Re-index From Scratch", use_container_width=True):
            def reset_and_ingest() -> IngestionStats:
                ingestor = DocumentIngestor(CONFIG)
                ingestor.reset_database()
                return ingestor.ingest_directory()
            run_ingestion(reset_and_ingest)

    if uploaded_files and st.button("Index Uploaded Files", use_container_width=True):
        def ingest_uploads() -> IngestionStats:
            aggregate = IngestionStats(0, 0, 0, 0, 0, 0)
            ingestor = DocumentIngestor(CONFIG)
            for uploaded in uploaded_files:
                stats = ingestor.ingest_uploaded_file(uploaded)
                aggregate = IngestionStats(
                    aggregate.documents_processed + stats.documents_processed,
                    aggregate.pages_extracted + stats.pages_extracted,
                    aggregate.chunks_created + stats.chunks_created,
                    aggregate.chunks_added + stats.chunks_added,
                    aggregate.skipped_duplicates + stats.skipped_duplicates,
                    stats.collection_count,
                )
            return aggregate
        run_ingestion(ingest_uploads)

    data_files = sorted(CONFIG.data_dir.glob("*"))
    if data_files:
        chips = "".join(f"<span class='source-chip'>{html.escape(path.name)}</span>" for path in data_files if path.is_file())
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.info("Add PDF, DOCX, or TXT documents to the data folder, or upload them above.")


def run_ingestion(action) -> None:
    try:
        with st.spinner("Indexing documents and generating embeddings..."):
            stats = action()
        st.success(
            f"Indexed {stats.chunks_added} new chunks from {stats.documents_processed} document(s). "
            f"Skipped {stats.skipped_duplicates} duplicate chunks."
        )
    except Exception as exc:
        st.error(str(exc))


def render_answer(result: RAGAnswer) -> None:
    answer = normalize_answer_markdown(result.answer)
    st.markdown(f"<div class='answer-box'>{answer_markdown_to_html(answer)}</div>", unsafe_allow_html=True)

    if result.citations and "I cannot find the answer in the provided documents" not in result.answer:
        st.markdown("#### Sources")
        st.markdown(
            "".join(f"<span class='source-chip'>{html.escape(citation)}</span>" for citation in result.citations),
            unsafe_allow_html=True,
        )

    st.download_button(
        "Download Answer",
        data=result.answer,
        file_name="bookexpert-answer.txt",
        mime="text/plain",
        use_container_width=True,
    )

    with st.expander("Retrieved Chunks", expanded=False):
        for index, chunk in enumerate(result.chunks, start=1):
            st.markdown(f"**Chunk {index}: {chunk.citation} | Relevance {chunk.relevance:.2f}**")
            st.write(chunk.text)


def normalize_answer_markdown(answer: str) -> str:
    cleaned = answer.strip()
    replacements = {
        " * **": "\n- **",
        " **Programming": "\n- **Programming",
        " **Web": "\n- **Web",
        " **Databases": "\n- **Databases",
        " **Machine": "\n- **Machine",
        " **Additional": "\n- **Additional",
        " **Soft": "\n- **Soft",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned


def answer_markdown_to_html(markdown_text: str) -> str:
    lines = [line.strip() for line in markdown_text.splitlines() if line.strip()]
    html_parts: list[str] = []
    in_list = False

    for line in lines:
        if line.startswith(("- ", "* ")):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{inline_markdown_to_html(line[2:].strip())}</li>")
            continue

        if in_list:
            html_parts.append("</ul>")
            in_list = False
        html_parts.append(f"<p>{inline_markdown_to_html(line)}</p>")

    if in_list:
        html_parts.append("</ul>")
    return "".join(html_parts)


def inline_markdown_to_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", escaped)


def render_question_panel() -> None:
    st.markdown("### Ask BookExpert")
    question = st.text_area(
        "Question",
        placeholder="Example: What are the most important findings in the indexed documents?",
        height=120,
        label_visibility="collapsed",
    )
    col_a, col_b = st.columns([2, 1])
    with col_a:
        ask = st.button("Search Documents", use_container_width=True)
    with col_b:
        top_k = st.slider("Top K", min_value=3, max_value=8, value=CONFIG.top_k)

    if ask:
        try:
            if not question.strip():
                st.warning("Enter a question before searching.")
                return
            with st.spinner("Retrieving context and drafting a grounded answer..."):
                result = RAGPipeline(CONFIG).answer(question, top_k=top_k)
            st.session_state.history.append({"question": question, "answer": result.answer})
            render_answer(result)
        except Exception as exc:
            st.error(str(exc))


def render_history() -> None:
    if not st.session_state.history:
        return
    st.markdown("### Query History")
    for index, item in enumerate(st.session_state.history[::-1], start=1):
        with st.expander(f"{index}. {item['question']}", expanded=False):
            st.write(item["answer"])


def render_footer() -> None:
    st.markdown(
        """
        <div class="footer-bar">
            <div>
                <div class="footer-title">BookExpert</div>
                <p>AI Engineering Internship Assignment</p>
                <p>Built with Gemini, ChromaDB, and Streamlit</p>
            </div>
            <div>
                <div class="footer-title">Developed By</div>
                <p>Adarsh Bhoja</p>
                <p><a href="mailto:adarshboja70@gmail.com">adarshboja70@gmail.com</a></p>
            </div>
            <div>
                <div class="footer-title">Contact</div>
                <p>7013650721</p>
                <p>Grounded document Q&amp;A with citations</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="BookExpert", layout="wide")
    init_state()
    apply_theme(st.session_state.theme)
    stats = RAGPipeline(CONFIG).database_stats()
    render_sidebar(stats)
    render_hero()
    st.write("")
    render_dashboard(stats)
    st.write("")
    left, right = st.columns([1.05, 1.55], gap="large")
    with left:
        render_file_management()
    with right:
        render_question_panel()
    render_history()
    render_footer()


if __name__ == "__main__":
    main()
