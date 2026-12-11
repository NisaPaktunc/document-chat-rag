"""
app.py — Gradio Frontend (DocuMind)
====================================
Sidebar + ana alan düzeni, dil seçimi (TR/EN), doküman yönetimi
(yükleme, aktif/pasif, önizleme, silme), sohbet, özet, soru önerisi
ve sohbet geçmişini dışa aktarma.
"""
from __future__ import annotations

import datetime
import os
import tempfile
from typing import Optional, Tuple
from urllib.parse import quote

import gradio as gr
import httpx

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
TIMEOUT = 180.0
ALL_DOCS = "__all__"  # Özet dropdown'ında "tümü" seçeneğinin sabit değeri

_HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

# ── Dil Çevirileri ──────────────────────────────────────────────────
LANGS = {
    "Türkçe": {
        "upload_header": "### 📤 Dosya Yükleme", "files": "Dosyalar",
        "upload": "📤 Yükle", "upload_result": "Sonuç",
        "docs_header": "### 📂 Doküman Yönetimi", "select_doc": "Doküman seçin",
        "refresh": "🔄 Güncelle", "toggle": "Aç/Kapat", "preview": "👁️ Önizle",
        "delete": "🗑️ Sil", "action_result": "İşlem sonucu",
        "danger": "⚠️ Tehlikeli Bölge", "delete_all": "Tüm Dokümanları Sil",
        "system": "🏥 Sistem", "health": "Kontrol Et",
        "preview_title": "👁️ Önizleme", "preview_ph": "*Bir doküman seçip Önizle'ye tıklayın.*",
        "summary_title": "📝 Özet", "summary_ph": "*Doküman seçip Özetle'ye tıklayın.*",
        "summarize": "📝 Özetle", "document": "Doküman", "all_docs": "(Tüm aktif dokümanlar)",
        "suggest_title": "💡 Soru Önerileri", "suggest": "💡 Öneri Üret",
        "chat_header": "### 💬 Sohbet", "chat_ph": "Doküman yükleyin ve soru sorun! 💡",
        "ph_question": "Dokümanlarınız hakkında bir soru yazın...", "send": "Gönder 🚀",
        "top_k": "Sonuç sayısı (top_k)", "clear": "🗑️ Temizle", "export": "📥 Dışa Aktar",
        "download": "İndirme",
        "no_doc": "Henüz doküman yüklenmemiş", "no_connect": "Backend'e bağlanılamadı",
        "active": "aktif", "inactive": "pasif", "documents": "doküman", "chunks": "chunk",
        "files_done": "dosya işlendi", "chunks_added": "chunk eklendi",
        "export_header": "DocuMind — Sohbet Geçmişi", "you": "Siz", "assistant": "DocuMind",
        "truncated": "(kırpıldı)", "confirm_delete": "Silmek için önce bir doküman seçin.",
    },
    "English": {
        "upload_header": "### 📤 Upload Files", "files": "Files",
        "upload": "📤 Upload", "upload_result": "Result",
        "docs_header": "### 📂 Document Management", "select_doc": "Select document",
        "refresh": "🔄 Refresh", "toggle": "Toggle", "preview": "👁️ Preview",
        "delete": "🗑️ Delete", "action_result": "Action result",
        "danger": "⚠️ Danger Zone", "delete_all": "Delete All Documents",
        "system": "🏥 System", "health": "Check",
        "preview_title": "👁️ Preview", "preview_ph": "*Select a document and click Preview.*",
        "summary_title": "📝 Summary", "summary_ph": "*Select a document and click Summarize.*",
        "summarize": "📝 Summarize", "document": "Document", "all_docs": "(All active documents)",
        "suggest_title": "💡 Question Suggestions", "suggest": "💡 Suggest",
        "chat_header": "### 💬 Chat", "chat_ph": "Upload documents and ask questions! 💡",
        "ph_question": "Ask a question about your documents...", "send": "Send 🚀",
        "top_k": "Results count (top_k)", "clear": "🗑️ Clear", "export": "📥 Export",
        "download": "Download",
        "no_doc": "No documents uploaded yet", "no_connect": "Cannot connect to backend",
        "active": "active", "inactive": "inactive", "documents": "documents", "chunks": "chunks",
        "files_done": "file(s) processed", "chunks_added": "chunks added",
        "export_header": "DocuMind — Chat History", "you": "You", "assistant": "DocuMind",
        "truncated": "(truncated)", "confirm_delete": "Select a document to delete first.",
    },
}
DEFAULT_LANG = "Türkçe"


def t(lang: str, key: str) -> str:
    return LANGS.get(lang, LANGS[DEFAULT_LANG]).get(key, key)


# ── Backend Yardımcıları ────────────────────────────────────────────

def _request(method: str, path: str, lang: str, timeout: float = TIMEOUT, **kwargs) -> Tuple[Optional[dict], Optional[str]]:
    """
    Backend'e istek atar. (json, None) veya (None, hata_mesajı) döndürür.
    """
    try:
        resp = httpx.request(method, f"{BACKEND_URL}{path}", headers=_HEADERS, timeout=timeout, **kwargs)
    except httpx.ConnectError:
        return None, f"❌ {t(lang, 'no_connect')}"
    except httpx.TimeoutException:
        return None, "❌ Timeout"
    except Exception as e:  # pragma: no cover - beklenmeyen ağ hataları
        return None, f"❌ {e}"

    try:
        data = resp.json()
    except ValueError:
        data = None

    if resp.status_code >= 400:
        detail = data.get("detail") if isinstance(data, dict) else None
        return None, f"❌ HTTP {resp.status_code}: {detail or resp.text[:300]}"
    return data, None


def _doc_path(prefix: str, name: str) -> str:
    """Dosya adını URL'de güvenle kullanmak için kodlar."""
    return f"{prefix}/{quote(name, safe='')}"


# ── Doküman listesi / istatistikler ─────────────────────────────────

def _fetch_documents(lang: str):
    data, err = _request("GET", "/documents", lang, timeout=15.0)
    return data, err


def refresh_all(lang: str):
    """İstatistikleri, doküman listesini ve tüm dropdown'ları günceller."""
    data, err = _fetch_documents(lang)
    if err:
        stats = f"🔴 {t(lang, 'no_connect')}"
        doc_md = f"**{t(lang, 'no_connect')}**"
        details = []
    else:
        details = data.get("details", [])
        stats = (f"📄 {data.get('total_documents', 0)} {t(lang, 'documents')}  |  "
                 f"🧩 {data.get('total_chunks', 0)} {t(lang, 'chunks')}")
        if details:
            doc_md = "\n".join(
                f"- {'🟢' if d['active'] else '⚪'} **{d['name']}** "
                f"— {d['chunks']} {t(lang, 'chunks')}, "
                f"{t(lang, 'active') if d['active'] else t(lang, 'inactive')}"
                for d in details
            )
        else:
            doc_md = f"*{t(lang, 'no_doc')}*"

    names = [d["name"] for d in details]
    first = names[0] if names else None
    return (
        stats,
        doc_md,
        gr.update(choices=names, value=first),
        gr.update(choices=[(t(lang, "all_docs"), ALL_DOCS)] + [(n, n) for n in names], value=ALL_DOCS),
        gr.update(choices=names, value=first),
    )


# ── Upload ──────────────────────────────────────────────────────────

def upload_files(file_list, lang):
    if not file_list:
        return f"⚠️ {t(lang, 'files')}?"
    handles = []
    try:
        multipart = []
        for f in file_list:
            path = f.name if hasattr(f, "name") else str(f)
            fh = open(path, "rb")
            handles.append(fh)
            multipart.append(("files", (os.path.basename(path), fh)))
        data, err = _request("POST", "/upload", lang, files=multipart)
    finally:
        for fh in handles:
            fh.close()

    if err:
        return err
    msg = f"✅ {data['files_processed']} {t(lang, 'files_done')}, {data['chunks_added']} {t(lang, 'chunks_added')}"
    if data.get("errors"):
        msg += "\n⚠️ " + "\n⚠️ ".join(data["errors"])
    return msg


# ── Chat ────────────────────────────────────────────────────────────

def chat_ask(message, chatbot_history, server_history, top_k, lang):
    chatbot_history = list(chatbot_history or [])
    server_history = list(server_history or [])
    if not message or not message.strip():
        return chatbot_history, "", server_history

    data, err = _request(
        "POST", "/chat", lang,
        json={"question": message.strip(), "history": server_history, "k": int(top_k)},
    )
    if err:
        answer = err
    else:
        answer = data["answer"]
        if data.get("sources"):
            answer += "\n\n" + "\n".join(f"📄 {s}" for s in data["sources"])
        server_history = data.get("history", server_history)

    chatbot_history.append({"role": "user", "content": message})
    chatbot_history.append({"role": "assistant", "content": answer})
    return chatbot_history, "", server_history


def send_suggestion(q, chatbot_history, server_history, top_k, lang):
    if not q or q in ("—", "⚠️", "❌"):
        return chatbot_history or [], "", server_history or []
    return chat_ask(q, chatbot_history, server_history, top_k, lang)


# ── Özet / Öneri ───────────────────────────────────────────────────

def summarize(doc_choice, lang):
    payload = {}
    if doc_choice and doc_choice != ALL_DOCS:
        payload["document_name"] = doc_choice
    data, err = _request("POST", "/summarize", lang, json=payload)
    return err or data.get("summary", "—")


def suggest_questions(doc_name, lang):
    if not doc_name:
        return "⚠️", "⚠️", "⚠️"
    data, err = _request("POST", "/suggest_questions", lang, json={"document_name": doc_name}, timeout=60.0)
    if err:
        return err, "—", "—"
    qs = list(data.get("questions", []))[:3]
    while len(qs) < 3:
        qs.append("—")
    return qs[0], qs[1], qs[2]


# ── Doküman işlemleri ──────────────────────────────────────────────

def toggle_doc(doc_name, lang):
    if not doc_name:
        return f"⚠️ {t(lang, 'select_doc')}"
    data, err = _request("POST", _doc_path("/toggle_document", doc_name), lang, timeout=15.0)
    return err or data.get("message", "OK")


def preview_doc(doc_name, lang):
    if not doc_name:
        return f"⚠️ {t(lang, 'select_doc')}"
    data, err = _request("GET", _doc_path("/preview", doc_name), lang, timeout=15.0)
    if err:
        return err
    trunc = f" *{t(lang, 'truncated')}*" if data.get("truncated") else ""
    return f"**{doc_name}**{trunc}\n\n---\n\n{data.get('preview', '')}"


def delete_single_doc(doc_name, lang):
    if not doc_name:
        return f"⚠️ {t(lang, 'confirm_delete')}"
    data, err = _request("DELETE", _doc_path("/documents", doc_name), lang, timeout=30.0)
    return err or f"🗑️ {data.get('message', 'OK')}"


def delete_all(lang):
    data, err = _request("DELETE", "/documents", lang, timeout=30.0)
    return err or data.get("message", "OK")


def health_check(lang):
    try:
        resp = httpx.get(f"{BACKEND_URL}/health", timeout=10.0)
        d = resp.json()
    except Exception:
        return f"🔴 {t(lang, 'no_connect')}"
    icon = "🟢" if d.get("status") == "healthy" else "🔴"
    up = d.get("uptime_seconds", 0) / 60
    return (f"{icon} {d.get('status')} | 📄 {d.get('total_documents', 0)} | "
            f"🧩 {d.get('total_chunks', 0)} | ⏱️ {up:.1f}m")


# ── Dışa aktarma ───────────────────────────────────────────────────

def export_chat(chatbot_history, lang):
    if not chatbot_history:
        return gr.update(value=None, visible=False)
    now = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    lines = [t(lang, "export_header"), now, "=" * 50, ""]
    for msg in chatbot_history:
        role = t(lang, "you") if msg.get("role") == "user" else t(lang, "assistant")
        lines += [f"[{role}]", str(msg.get("content", "")), "-" * 40, ""]
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".txt", prefix="documind_chat_", mode="w", encoding="utf-8",
    ) as tmp:
        tmp.write("\n".join(lines))
    return gr.update(value=tmp.name, visible=True)


# =====================================================================
# GRADIO UI
# =====================================================================
CSS = """
.main-title h1 {
    font-size: 1.8em;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 800; text-align: center;
}
.sidebar { border-right: 1px solid #e5e7eb; }
.stat-box { background: linear-gradient(135deg, #667eea22, #764ba222);
    border-radius: 12px; padding: 12px; text-align: center; font-weight: 600; }
footer { display: none !important; }
"""

L = lambda key: t(DEFAULT_LANG, key)  # noqa: E731 — başlangıç etiketleri

with gr.Blocks(
    title="DocuMind — RAG Chat",
    theme=gr.themes.Soft(primary_hue=gr.themes.colors.indigo, secondary_hue=gr.themes.colors.purple),
    css=CSS,
) as demo:

    server_history = gr.State([])

    # ── Üst bar ──
    with gr.Row():
        gr.HTML('<div class="main-title"><h1>📚 DocuMind</h1></div>')
        lang_dd = gr.Dropdown(choices=list(LANGS), value=DEFAULT_LANG,
                              label="🌐", scale=0, min_width=120)

    with gr.Row():
        # ═══════════════ SOL KENAR ÇUBUĞU ═══════════════
        with gr.Column(scale=1, min_width=320, elem_classes=["sidebar"]):
            stats_box = gr.Markdown("📊 ...", elem_classes=["stat-box"])
            refresh_btn = gr.Button(L("refresh"), size="sm")

            upload_md = gr.Markdown(L("upload_header"))
            file_input = gr.File(label=L("files"), file_types=[".txt", ".pdf", ".doc", ".docx"],
                                 file_count="multiple", height=120)
            upload_btn = gr.Button(L("upload"), variant="primary")
            upload_result = gr.Textbox(label=L("upload_result"), interactive=False, lines=2)

            docs_md = gr.Markdown(L("docs_header"))
            doc_list = gr.Markdown(f"*{L('no_doc')}*")
            doc_select = gr.Dropdown(label=L("select_doc"), choices=[], interactive=True)

            with gr.Row():
                toggle_btn = gr.Button(L("toggle"), size="sm", min_width=80)
                preview_btn = gr.Button(L("preview"), size="sm", min_width=80)
                del_btn = gr.Button(L("delete"), size="sm", variant="stop", min_width=60)

            action_result = gr.Textbox(label=L("action_result"), interactive=False, lines=1)

            with gr.Accordion(L("danger"), open=False) as danger_acc:
                del_all_btn = gr.Button(L("delete_all"), variant="stop")
                del_all_result = gr.Textbox(interactive=False, lines=1, show_label=False)

            with gr.Accordion(L("system"), open=False) as system_acc:
                health_out = gr.Textbox(interactive=False, lines=1, show_label=False)
                health_btn = gr.Button(L("health"), size="sm")

        # ═══════════════ ANA ALAN ═══════════════
        with gr.Column(scale=3):
            with gr.Accordion(L("preview_title"), open=False) as preview_acc:
                preview_output = gr.Markdown(L("preview_ph"))

            with gr.Accordion(L("summary_title"), open=False) as summary_acc:
                sum_doc_dd = gr.Dropdown(label=L("document"), choices=[(L("all_docs"), ALL_DOCS)],
                                         value=ALL_DOCS, interactive=True)
                sum_btn = gr.Button(L("summarize"), variant="primary")
                sum_output = gr.Markdown(L("summary_ph"))

            with gr.Accordion(L("suggest_title"), open=False) as suggest_acc:
                sug_doc_dd = gr.Dropdown(label=L("document"), choices=[], interactive=True)
                sug_btn = gr.Button(L("suggest"), variant="primary")
                with gr.Row():
                    sq1 = gr.Button("—", size="sm")
                    sq2 = gr.Button("—", size="sm")
                    sq3 = gr.Button("—", size="sm")

            chat_md = gr.Markdown(L("chat_header"))
            chatbot = gr.Chatbot(height=380, type="messages", show_copy_button=True,
                                 placeholder=L("chat_ph"))
            with gr.Row():
                chat_input = gr.Textbox(placeholder=L("ph_question"), scale=5, lines=1,
                                        max_lines=3, show_label=False)
                ask_btn = gr.Button(L("send"), variant="primary", scale=1, min_width=100)

            with gr.Row():
                top_k_slider = gr.Slider(minimum=1, maximum=20, value=5, step=1,
                                         label=L("top_k"), scale=2)
                clear_btn = gr.Button(L("clear"), size="sm", scale=0, min_width=100)
                export_btn = gr.Button(L("export"), size="sm", scale=0, min_width=120)
            export_file = gr.File(label=L("download"), visible=False)

    # ═══════════════ OLAYLAR ═══════════════
    refresh_outputs = [stats_box, doc_list, doc_select, sum_doc_dd, sug_doc_dd]

    # Dil değişimi: tüm etiketleri günceller, ardından listeleri yeniler
    lang_components = [
        refresh_btn, upload_md, file_input, upload_btn, upload_result, docs_md, doc_select,
        toggle_btn, preview_btn, del_btn, action_result, danger_acc, del_all_btn, system_acc,
        health_btn, preview_acc, summary_acc, sum_btn, suggest_acc, sug_doc_dd, sug_btn,
        chat_md, chatbot, chat_input, ask_btn, top_k_slider, clear_btn, export_btn, export_file,
    ]

    def apply_language(lang):
        T = lambda key: t(lang, key)  # noqa: E731
        return [
            gr.update(value=T("refresh")),
            gr.update(value=T("upload_header")),
            gr.update(label=T("files")),
            gr.update(value=T("upload")),
            gr.update(label=T("upload_result")),
            gr.update(value=T("docs_header")),
            gr.update(label=T("select_doc")),
            gr.update(value=T("toggle")),
            gr.update(value=T("preview")),
            gr.update(value=T("delete")),
            gr.update(label=T("action_result")),
            gr.update(label=T("danger")),
            gr.update(value=T("delete_all")),
            gr.update(label=T("system")),
            gr.update(value=T("health")),
            gr.update(label=T("preview_title")),
            gr.update(label=T("summary_title")),
            gr.update(value=T("summarize")),
            gr.update(label=T("suggest_title")),
            gr.update(label=T("document")),
            gr.update(value=T("suggest")),
            gr.update(value=T("chat_header")),
            gr.update(placeholder=T("chat_ph")),
            gr.update(placeholder=T("ph_question")),
            gr.update(value=T("send")),
            gr.update(label=T("top_k")),
            gr.update(value=T("clear")),
            gr.update(value=T("export")),
            gr.update(label=T("download")),
        ]

    lang_dd.change(apply_language, inputs=[lang_dd], outputs=lang_components).then(
        refresh_all, inputs=[lang_dd], outputs=refresh_outputs)
    lang_dd.change(lambda lang: gr.update(label=t(lang, "document")),
                   inputs=[lang_dd], outputs=[sum_doc_dd])

    # Açılışta ve manuel yenilemede listeler
    demo.load(refresh_all, inputs=[lang_dd], outputs=refresh_outputs)
    refresh_btn.click(refresh_all, inputs=[lang_dd], outputs=refresh_outputs)

    # Yükleme → otomatik yenileme
    upload_btn.click(upload_files, inputs=[file_input, lang_dd], outputs=[upload_result],
                     show_progress="full").then(
        refresh_all, inputs=[lang_dd], outputs=refresh_outputs)

    # Doküman işlemleri → otomatik yenileme
    toggle_btn.click(toggle_doc, inputs=[doc_select, lang_dd], outputs=[action_result]).then(
        refresh_all, inputs=[lang_dd], outputs=refresh_outputs)
    del_btn.click(delete_single_doc, inputs=[doc_select, lang_dd], outputs=[action_result]).then(
        refresh_all, inputs=[lang_dd], outputs=refresh_outputs)
    del_all_btn.click(delete_all, inputs=[lang_dd], outputs=[del_all_result]).then(
        refresh_all, inputs=[lang_dd], outputs=refresh_outputs)
    preview_btn.click(preview_doc, inputs=[doc_select, lang_dd], outputs=[preview_output]).then(
        lambda: gr.update(open=True), outputs=[preview_acc])

    health_btn.click(health_check, inputs=[lang_dd], outputs=[health_out])

    # Özet ve öneriler
    sum_btn.click(summarize, inputs=[sum_doc_dd, lang_dd], outputs=[sum_output], show_progress="full")
    sug_btn.click(suggest_questions, inputs=[sug_doc_dd, lang_dd], outputs=[sq1, sq2, sq3],
                  show_progress="minimal")
    for sq_btn in (sq1, sq2, sq3):
        sq_btn.click(send_suggestion,
                     inputs=[sq_btn, chatbot, server_history, top_k_slider, lang_dd],
                     outputs=[chatbot, chat_input, server_history])

    # Sohbet
    chat_args = dict(
        inputs=[chat_input, chatbot, server_history, top_k_slider, lang_dd],
        outputs=[chatbot, chat_input, server_history],
        show_progress="minimal",
    )
    ask_btn.click(chat_ask, **chat_args)
    chat_input.submit(chat_ask, **chat_args)

    clear_btn.click(lambda: ([], "", []), outputs=[chatbot, chat_input, server_history])
    export_btn.click(export_chat, inputs=[chatbot, lang_dd], outputs=[export_file])

# =====================================================================
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
