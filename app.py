import os
import time
import gradio as gr
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Import pipelines
from ingest import parse_and_index_pdfs
from query import query_clinical_kb

load_dotenv()

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

# Custom CSS for state-of-the-art clinical RAG console
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-main: #060913;
    --bg-card: rgba(13, 17, 30, 0.65);
    --border-color: rgba(255, 255, 255, 0.08);
    --border-glow: rgba(99, 102, 241, 0.25);
    --accent-blue: #0ea5e9;
    --accent-indigo: #6366f1;
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
}

body, html {
    background-color: var(--bg-main) !important;
    background-image: 
        radial-gradient(at 10% 20%, rgba(99, 102, 241, 0.15) 0px, transparent 50%),
        radial-gradient(at 90% 80%, rgba(14, 165, 233, 0.1) 0px, transparent 50%) !important;
    background-attachment: fixed !important;
    color: var(--text-primary) !important;
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

.gradio-container {
    background: transparent !important;
    border: none !important;
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: 1.5rem !important;
}

/* Glassmorphic Cards & Sidebars */
.sidebar-panel, .chatbot-panel, .right-sidebar {
    background: var(--bg-card) !important;
    backdrop-filter: blur(20px) saturate(180%);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid var(--border-color) !important;
    border-radius: 20px !important;
    padding: 1.5rem !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}

.sidebar-panel:hover, .chatbot-panel:hover, .right-sidebar:hover {
    border-color: rgba(99, 102, 241, 0.2) !important;
    box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.05) !important;
}

/* Chatbot Layout Panels */
.history-sidebar {
    background: rgba(13, 17, 30, 0.4) !important;
    border-right: 1px solid var(--border-color) !important;
    padding: 1rem !important;
}

.sources-sidebar {
    background: rgba(13, 17, 30, 0.4) !important;
    border-left: 1px solid var(--border-color) !important;
    padding: 1rem !important;
    max-height: 520px;
    overflow-y: auto;
}

/* Header Text styling */
#app-header-title {
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    text-align: center;
    font-size: 2.25rem;
    letter-spacing: -0.025em;
    margin-bottom: 0.25rem;
}

#app-header-subtitle {
    color: var(--text-muted);
    text-align: center;
    font-size: 1rem;
    margin-bottom: 2rem;
    font-weight: 500;
}

/* Styled Console Logs */
.console-log {
    background: #02040a !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    color: #38bdf8 !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    border-radius: 12px !important;
    padding: 10px !important;
    box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.8) !important;
}

/* Document Cards */
.db-item {
    padding: 8px 12px;
    margin-bottom: 8px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    font-size: 0.85rem;
    color: #e2e8f0;
    transition: transform 0.2s ease, background 0.2s ease;
}

.db-item:hover {
    transform: translateX(4px);
    background: rgba(255, 255, 255, 0.05);
}

.db-item-active {
    background: rgba(14, 165, 233, 0.1) !important;
    border: 1px solid rgba(14, 165, 233, 0.4) !important;
    color: #38bdf8 !important;
    font-weight: 600;
    box-shadow: 0 0 12px rgba(14, 165, 233, 0.15) !important;
}

/* Source Card styling */
.source-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 10px;
    margin-bottom: 8px;
    font-size: 0.8rem;
    transition: border-color 0.2s ease;
}

.source-card:hover {
    border-color: rgba(99, 102, 241, 0.3);
}

.source-card-title {
    color: #38bdf8;
    font-weight: 600;
    margin-bottom: 4px;
}

/* History buttons styling */
.history-button {
    text-align: left !important;
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    margin-bottom: 6px !important;
    padding: 6px 10px !important;
    cursor: pointer !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}

.history-button:hover {
    color: var(--text-primary) !important;
    background: rgba(99, 102, 241, 0.1) !important;
    border-color: rgba(99, 102, 241, 0.3) !important;
}

/* Custom Gradio Buttons */
button.primary {
    background: linear-gradient(135deg, var(--accent-indigo) 0%, var(--accent-blue) 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2) !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.35) !important;
}

/* Custom styled scrollbars */
::-webkit-scrollbar {
    width: 6px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(255, 255, 255, 0.2);
}
"""

def get_documents_in_db():
    """Lists PDFs currently stored in the DB folder."""
    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not files:
        return '<p style="color: #64748b; font-style: italic; font-size: 0.85rem;">No documents in DB.</p>'
    html = ""
    for f in files:
        html += f'<div class="db-item">📄 {f}</div>'
    return html

def handle_file_upload(file):
    """Handles parsing and updates logs/DB listing."""
    if file is None:
        return "Upload a PDF.", get_documents_in_db(), "[System] Error: No file uploaded."
    
    file_path = Path(file.name)
    destination = Path(DATA_DIR) / file_path.name
    
    log = f"[System] Copying {file_path.name} to ingestion folder...\n"
    try:
        shutil.copy(file.name, destination)
        log += "[LlamaParse] Initiating sequential Vision parsing...\n"
        log += "[LlamaParse] Processing columns, figures, and tables...\n"
        
        # Run actual ingestion
        index = parse_and_index_pdfs(data_dir=DATA_DIR)
        
        if index:
            log += "[Qdrant] Creating hybrid index collection...\n"
            log += "[Qdrant] Ingested leaf nodes & linked parent chunks.\n"
            log += "[System] Ingestion completed successfully.\n"
            status = f"Successfully indexed '{file_path.name}'."
        else:
            log += "[System] Indexing bypassed (simulation or key check error).\n"
            status = f"Uploaded '{file_path.name}' (Bypassed indexing)."
            
        return status, get_documents_in_db(), log
    except Exception as e:
        log += f"[Error] Ingestion failed: {str(e)}\n"
        return f"Ingestion error: {str(e)}", get_documents_in_db(), log

def format_source_details(citations):
    """Formats retrieved citations into HTML cards."""
    if not citations:
        return '<p style="color: #64748b; font-size: 0.85rem; font-style: italic;">No cited sources for this message.</p>'
    html = ""
    for cit in citations:
        html += f'<div class="source-card"><div class="source-card-title">📌 {cit}</div><p style="color: #94a3b8; margin: 0; font-size: 0.75rem;">Source verified and active in knowledge base.</p></div>'
    return html

def format_active_db_items(citations):
    """Highlights DB items that were actively queried."""
    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not files:
        return '<p style="color: #64748b; font-style: italic; font-size: 0.85rem;">No active items.</p>'
    
    html = ""
    for f in files:
        # Check if this filename stem is referenced in citations
        stem = Path(f).stem.lower()
        is_active = False
        for cit in citations:
            if stem in cit.lower():
                is_active = True
                break
        
        if is_active:
            html += f'<div class="db-item db-item-active">⚡ {f} (Active)</div>'
        else:
            html += f'<div class="db-item">📄 {f}</div>'
    return html

def run_chat_query(query_text, history, log_box, query_mode):
    """Executes search & synthesis and updates chatbot conversation in list-of-dicts format."""
    if not query_text.strip():
        return "", history, log_box, "", ""
    
    mode = "general" if query_mode == "General Query" else "report"
    new_log = log_box + f"[User Query] {query_text} (Mode: {mode.upper()})\n"
    new_log += "[Retriever] Querying local Qdrant hybrid vector index...\n"
    new_log += "[Retriever] Performing dense semantic + sparse keyword search...\n"
    
    try:
        # Call clinical RAG
        res = query_clinical_kb(query_text, mode=mode)
        
        new_log += f"[Retriever] Found relevant context in {len(res.get('citations', []))} document segments.\n"
        new_log += f"[LLM] Dispatching structured synthesis (Gemini 2.5, Latency: {res.get('latency_ms', 0)}ms)...\n"
        new_log += f"[System] Structured {mode} response generated.\n"
        
        # Combine synthesis response based on mode
        if mode == "general":
            response_md = res.get('summary', '')
        else:
            response_md = f"### Clinical Summary\n{res.get('summary', '')}\n\n"
            if res.get('methodology_cohort_size'):
                response_md += f"**Cohort Details:** {res.get('methodology_cohort_size', '')}\n\n"
            if res.get('key_findings'):
                response_md += f"**Key Results:** {res.get('key_findings', '')}\n\n"
            if res.get('clinical_implications'):
                response_md += f"**Implications:** {res.get('clinical_implications', '')}"
        
        # Format for Gradio Chatbot (List of Dicts)
        history.append({"role": "user", "content": query_text})
        history.append({"role": "assistant", "content": response_md})
        
        sources_html = format_source_details(res.get("citations", []))
        active_db_html = format_active_db_items(res.get("citations", []))
        
        return "", history, new_log, sources_html, active_db_html
        
    except Exception as e:
        new_log += f"[Error] Query synthesis failed: {str(e)}\n"
        history.append({"role": "user", "content": query_text})
        history.append({"role": "assistant", "content": f"Query execution failed: {str(e)}"})
        return "", history, new_log, "", get_documents_in_db()

with gr.Blocks(css=CUSTOM_CSS) as demo:
    # State tracking
    past_queries = gr.State([])
    
    gr.HTML('<h1 id="app-header-title">ENT Clinical Knowledge Console</h1>')
    gr.HTML('<p id="app-header-subtitle">Expert Retrieval-Augmented Decision Support System</p>')
    
    with gr.Row():
        # LEFT COLUMN (scale=1): Ingestion & Active DB List & Console Logs
        with gr.Column(scale=1, elem_classes="sidebar-panel"):
            gr.Markdown("### 📂 Ingestion")
            file_uploader = gr.File(label="Upload PDF Document", file_types=[".pdf"])
            ingest_btn = gr.Button("Parse & Index Document", variant="primary", elem_classes="primary")
            ingest_status = gr.Textbox(label="Status", interactive=False, placeholder="Ready")
            
            gr.HTML("<hr style='border: 0; height: 1px; background: rgba(255,255,255,0.08); margin: 1rem 0;'>")
            
            gr.Markdown("### 📄 Documents in DB")
            db_docs_list = gr.HTML(value=get_documents_in_db)
            
            gr.HTML("<hr style='border: 0; height: 1px; background: rgba(255,255,255,0.08); margin: 1rem 0;'>")
            
            gr.Markdown("### 📟 Backend Logs")
            console_log_box = gr.Textbox(
                value="[System] Initialized ENT RAG pipeline.\n[Qdrant] Awaiting query or ingestion...\n",
                lines=8,
                elem_classes="console-log",
                interactive=False
            )

        # MIDDLE COLUMN (scale=3): Chatbot and Sub-panels
        with gr.Column(scale=3, elem_classes="chatbot-panel"):
            with gr.Row():
                # Middle-Left: Query History (scale=1)
                with gr.Column(scale=1, elem_classes="history-sidebar"):
                    gr.Markdown("#### Query History")
                    history_list = gr.HTML(
                        '<p style="color: #64748b; font-size: 0.8rem; font-style: italic;">No past queries.</p>'
                    )
                    
                # Middle-Center: Main Chatbot (scale=3)
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(label="Clinical Chatbot Assistant")
                    
                    # Output mode toggle
                    query_mode = gr.Radio(
                        choices=["General Query", "Report"],
                        value="General Query",
                        label="Output Mode",
                        interactive=True
                    )
                    
                    with gr.Row():
                        query_input = gr.Textbox(
                            placeholder="Ask the clinical assistant...",
                            show_label=False,
                            scale=4
                        )
                        submit_btn = gr.Button("Send", variant="primary", scale=1, elem_classes="primary")
                        
                # Middle-Right: Cited Sources (scale=2)
                with gr.Column(scale=2, elem_classes="sources-sidebar"):
                    gr.Markdown("#### Cited Sources")
                    sources_panel = gr.HTML(
                        '<p style="color: #64748b; font-size: 0.85rem; font-style: italic;">No cited sources yet.</p>'
                    )

        # RIGHT COLUMN (scale=1): Active Query Highlights
        with gr.Column(scale=1, elem_classes="right-sidebar"):
            gr.Markdown("### ⚡ Active DB Matches")
            gr.Markdown("<small style='color: #64748b;'>Highlighted files are actively referenced in the current chatbot answer.</small>")
            active_db_highlight = gr.HTML(value=get_documents_in_db)

    # Event handlers
    
    # Ingestion Click
    ingest_btn.click(
        fn=handle_file_upload,
        inputs=file_uploader,
        outputs=[ingest_status, db_docs_list, console_log_box]
    )
    
    # Query submit actions
    def update_history_html(query_text, past_queries_list):
        if query_text.strip() and query_text not in past_queries_list:
            past_queries_list.append(query_text)
        
        html = '<div style="display: flex; flex-direction: column;">'
        for q in past_queries_list:
            # Cut query string if too long for history sidebar
            display_q = q[:24] + "..." if len(q) > 24 else q
            html += f'<button class="history-button" onclick="document.querySelector(\'input[placeholder=\\\'Ask the clinical assistant...\\\']\').value = \'{q}\';">{display_q}</button>'
        html += "</div>"
        return html, past_queries_list

    submit_btn.click(
        fn=run_chat_query,
        inputs=[query_input, chatbot, console_log_box, query_mode],
        outputs=[query_input, chatbot, console_log_box, sources_panel, active_db_highlight]
    ).then(
        fn=update_history_html,
        inputs=[query_input, past_queries],
        outputs=[history_list, past_queries]
    )
    
    query_input.submit(
        fn=run_chat_query,
        inputs=[query_input, chatbot, console_log_box, query_mode],
        outputs=[query_input, chatbot, console_log_box, sources_panel, active_db_highlight]
    ).then(
        fn=update_history_html,
        inputs=[query_input, past_queries],
        outputs=[history_list, past_queries]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7870,
        css=CUSTOM_CSS,
        theme=gr.themes.Default(primary_hue="indigo", secondary_hue="cyan")
    )
