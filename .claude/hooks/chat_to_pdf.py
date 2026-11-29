#!/usr/bin/env python3
"""Stop hook: archive this session's chat and rebuild Chat_History.pdf.

Reads the hook JSON on stdin (needs transcript_path, session_id), saves the
parsed messages to .claude/chat_archive/<session>.json (so history survives
transcript cleanup), then renders every archived session into one PDF.
"""
import json, re, sys, os, glob
from datetime import datetime
from xml.sax.saxutils import escape

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCHIVE = os.path.join(PROJECT, ".claude", "chat_archive")
OUT_PDF = os.path.join(PROJECT, "Chat_History.pdf")

STRIP = re.compile(r"<(system-reminder|command-[a-z-]+|local-command-[a-z-]+)>.*?</\1>", re.S)


def clean(text):
    return STRIP.sub("", text or "").strip()


def parse(transcript):
    msgs = []
    with open(transcript, encoding="utf-8") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except Exception:
                continue
            role = e.get("type")
            if role not in ("user", "assistant") or e.get("isMeta") or e.get("isSidechain"):
                continue
            content = (e.get("message") or {}).get("content")
            ts = e.get("timestamp", "")
            parts = []
            if isinstance(content, str):
                parts.append(clean(content))
            elif isinstance(content, list):
                for b in content:
                    t = b.get("type")
                    if t == "text":
                        parts.append(clean(b.get("text")))
                    elif t == "tool_use" and role == "assistant":
                        inp = b.get("input") or {}
                        hint = inp.get("description") or inp.get("file_path") or inp.get("command") or ""
                        parts.append(f"[tool: {b.get('name')}] {str(hint)[:200]}")
            text = "\n".join(p for p in parts if p)
            if not text:
                continue
            # merge consecutive assistant chunks into one block
            if msgs and msgs[-1]["role"] == role == "assistant":
                msgs[-1]["text"] += "\n" + text
            else:
                msgs.append({"role": role, "ts": ts, "text": text})
    return msgs


def fmt_ts(ts):
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ts


def build_pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    you = ParagraphStyle("u", parent=body, textColor=colors.HexColor("#1a4f8b"), fontName="Helvetica-Bold")
    bot = ParagraphStyle("a", parent=body, textColor=colors.HexColor("#8b3a1a"), fontName="Helvetica-Bold")

    sessions = []
    for f in glob.glob(os.path.join(ARCHIVE, "*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d["messages"]:
            sessions.append(d)
    sessions.sort(key=lambda d: d["messages"][0]["ts"])

    story = [Paragraph("Chat History", ss["Title"]),
             Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", ss["Italic"]), Spacer(1, 12)]
    for s in sessions:
        story.append(Paragraph(f"Session {escape(s['session_id'][:8])} — {fmt_ts(s['messages'][0]['ts'])}", ss["Heading2"]))
        for m in s["messages"]:
            label = "You" if m["role"] == "user" else "Claude"
            story.append(Paragraph(f"{label}  <font size=7 color='#888888'>{fmt_ts(m['ts'])}</font>",
                                   you if m["role"] == "user" else bot))
            story.append(Paragraph(escape(m["text"]).replace("\n", "<br/>"), body))
            story.append(Spacer(1, 8))
        story.append(Spacer(1, 14))

    tmp = OUT_PDF + ".tmp"
    SimpleDocTemplate(tmp, pagesize=A4, title="Chat History",
                      leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40).build(story)
    os.replace(tmp, OUT_PDF)


def main():
    data = json.load(sys.stdin)
    tp, sid = data.get("transcript_path"), data.get("session_id", "unknown")
    if tp and os.path.exists(tp):
        os.makedirs(ARCHIVE, exist_ok=True)
        with open(os.path.join(ARCHIVE, f"{sid}.json"), "w", encoding="utf-8") as fh:
            json.dump({"session_id": sid, "messages": parse(tp)}, fh, ensure_ascii=False, indent=1)
    build_pdf()


if __name__ == "__main__":
    main()
