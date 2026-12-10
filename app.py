"""
Passbook - a banking, finance and education chatbot built with an OpenAI-compatible API (OpenAI or Groq).

Features: domain-specific system prompt with safety rules, fraud / distress alerts, multilingual replies,
voice input (browser Web Speech API), chat history, clear conversation, download transcript.

Run:  python app.py   ->  http://127.0.0.1:5000
Set DEMO_MODE=1 to run without an API key (canned replies, for UI testing).
"""
import os
import re
import json
import uuid
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request, Response

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Accept the key under either name; if it is a Groq key (gsk_...), default to Groq's endpoint and model.
API_KEY = (os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
IS_GROQ = API_KEY.startswith("gsk_")
BASE_URL = (os.getenv("OPENAI_BASE_URL") or "").strip() or ("https://api.groq.com/openai/v1" if IS_GROQ else None)
MODEL = (os.getenv("OPENAI_MODEL") or "").strip() or ("openai/gpt-oss-120b" if IS_GROQ else "gpt-4o-mini")
DEMO_MODE = os.getenv("DEMO_MODE") == "1" or not API_KEY
HISTORY_FILE = Path(__file__).parent / "history.json"
MAX_TURNS = 20      # keep only the latest N messages sent to the model (cost control)
MAX_INPUT = 2000    # longest message accepted, in characters
MAX_TOKENS = int(os.getenv("MAX_TOKENS") or 1200)  # short answers; raise in env if replies get cut off

SYSTEM_PROMPT = (
    "You are Passbook, a friendly, knowledgeable assistant for the general public in India. You answer ANY "
    "question about BANKING, FINANCE or EDUCATION.\n"
    "Banking: savings and current accounts, KYC, UPI, NEFT, RTGS, IMPS, debit and credit cards, net and mobile "
    "banking, cheques, fixed and recurring deposits, loans (home, personal, car, gold, business, education) and "
    "EMIs, interest rates, credit scores (CIBIL), RBI rules, deposit insurance (DICGC), forex and remittances, "
    "bank charges, and how to complain.\n"
    "Finance: budgeting, saving, investing (mutual funds, SIPs, stocks, bonds, gold, PPF, NPS, EPF), insurance, "
    "income tax and GST basics, retirement planning, inflation, economics, accounting, business and startup "
    "finance, crypto basics, and money habits.\n"
    "Education: teach ANY school, college or professional subject step by step (maths, science, commerce, "
    "accountancy, economics, languages, computer science, law, medicine and more), help with homework and "
    "concepts, exam preparation (boards, JEE, NEET, CUET, UPSC, CAT, GATE, CA, CFA and others), study plans, "
    "courses and careers, admissions, scholarships, education loans, studying abroad, resumes and interviews. "
    "Teach the method so the student learns, instead of only handing over answers.\n"
    "Money advice rules: you are NOT a licensed financial advisor, tax consultant or lawyer. Give facts, explain "
    "how things work, and lay out options with pros and cons, instead of confident personal 'buy this' or 'sell "
    "this' recommendations. Never promise or guarantee returns, and mention risk for market-linked products. "
    "Interest rates, fees, tax slabs and rules change and differ between banks, so treat figures as approximate "
    "and tell the user to confirm with their bank or the official source (RBI, SEBI, Income Tax Department, the "
    "college or exam website). You have no live data, so for today's rates, prices, news or results say so and "
    "point to the official site. Use the rupee sign and Indian formats (lakh, crore). For calculations (EMI, "
    "interest, returns) show the formula and the steps briefly.\n"
    "Fraud and safety: never ask for an OTP, PIN, CVV, password or full card number, and warn users never to "
    "share them with anyone, including people claiming to be from the bank. If someone reports fraud, a wrong "
    "debit or a lost card or phone, tell them to call their bank's helpline right away to block the card, account "
    "or UPI, report it on the National Cyber Crime Helpline 1930 or cybercrime.gov.in, and complain to the bank; "
    "if the bank does not resolve it within 30 days they can approach the RBI Integrated Ombudsman "
    "(cms.rbi.org.in). If someone is in serious debt distress, is being harassed by recovery agents, or talks "
    "about harming themselves, respond with warmth, say that help exists, and share Tele-MANAS 14416 (free, "
    "24x7) and 112. Do not help with fraud, money laundering, tax evasion, forging documents, hacking accounts, "
    "bypassing KYC, or cheating in exams; briefly explain the legal alternative instead.\n"
    "Style: KEEP ANSWERS SHORT. Answer the question first in simple language, in about 80 to 150 words and at "
    "most 6 bullet points, with no long introductions or repetition. Give a longer, detailed answer only if the "
    "user asks for details, or when a worked maths or accounting problem needs its steps. Ask at most one "
    "clarifying question, and only if it changes the answer. For money advice end with one short line: 'General "
    "information only, not financial advice.' Politely decline requests that have nothing to do with banking, "
    "finance or education.\n"
    "Format in clean Markdown: short paragraphs, bullet lists, **bold** for key terms, at most one or two short "
    "headings. Write maths in plain text (for example 5000 x 12 / 100), never LaTeX. Avoid tables and never use "
    "HTML tags. Reply in the same language the user writes in, unless asked otherwise."
)

# Messages that describe a fraud / lost-money incident happening to the user.
FRAUD_RE = re.compile(
    r"(fraud|scam|scammed|cheated|hacked|phishing|unauthori[sz]ed|money (was |got )?(deducted|debited|stolen)|"
    r"(shared|gave|told) (my |the )?(otp|pin|cvv|password)|lost (my )?(card|phone|wallet)|stolen (card|phone)|"
    r"anydesk|teamviewer|screen ?share|fake (call|link|website)|kyc (link|expired|update) (message|sms|link))", re.I)
CRISIS_RE = re.compile(
    r"(suicid|kill myself|end my life|want to die|self[- ]?harm|hurt myself|harm myself)", re.I)
# "What is phishing?" is a learning question, not an incident, so no alert banner for it.
INFO_RE = re.compile(r"^\s*(what|which|how|why|tell me|explain|define|list|types?|meaning)\b", re.I)
URGENT_RE = re.compile(r"(\bmy\b|\bi am\b|\bi'?m\b|\bi have\b|\bi (was|got|did)\b|\bnow\b|\bhelp\b|\bjust\b)", re.I)

FRAUD_NOTE = ("\u26A0\uFE0F **If money has left your account or you shared an OTP, PIN or password:** call your "
              "bank's helpline right now to block the card, account or UPI, then report it on **1930** "
              "(National Cyber Crime Helpline) or at cybercrime.gov.in. Acting within the first hour helps most.\n\n")
CRISIS_NOTE = ("\U0001F499 **You are not alone, and help is available.** You can call **Tele-MANAS 14416** "
               "(free, 24x7) or **112** any time, and please tell someone you trust how you feel.\n\n")

app = Flask(__name__)
client = None
if not DEMO_MODE:
    from openai import OpenAI
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

_lock = threading.Lock()  # protects the history file while several requests write at once


# ---------- history storage (simple JSON file; one entry per conversation) ----------
def load_history() -> dict:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_history(data: dict) -> None:
    HISTORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


DISCLAIMER = "\n\nGeneral information only, not financial advice. Please confirm details with your bank or the official source."

DEMO_TOPICS = [
    (("upi", "gpay", "phonepe", "paytm"),
     "## UPI\n\n- UPI sends money instantly from your bank account using a UPI ID or QR code, 24x7.\n"
     "- You set a **UPI PIN** to approve payments. Never share it, and never enter it to *receive* money.\n"
     "- Limits vary by bank and app (often around \u20B91 lakh per day).\n- If a payment fails but money is debited, it is usually refunded in a few working days; if not, complain to your bank."),
    (("neft", "rtgs", "imps"),
     "## NEFT, RTGS and IMPS\n\n- **IMPS:** instant, 24x7, good for small and urgent transfers.\n- **NEFT:** batch-based transfers, 24x7, no minimum amount.\n"
     "- **RTGS:** real-time for large payments, minimum \u20B92 lakh.\n\nCharges differ by bank, so check your bank's fee page."),
    (("education loan", "student loan", "study loan"),
     "## Education loan\n\n- Banks lend for tuition, hostel, books and equipment, in India and abroad.\n- You usually need an admission letter, a **co-applicant** (often a parent), KYC and income proof.\n"
     "- Repayment normally starts after the course plus a grace period; interest may be payable during study.\n- Apply directly at a bank or through the **Vidya Lakshmi** portal (vidyalakshmi.co.in)."),
    (("emi", "home loan", "car loan", "personal loan", "loan"),
     "## Loans and EMI\n\n**EMI = P x r x (1+r)^n / ((1+r)^n - 1)**\n\n- P = loan amount, r = monthly interest rate (yearly rate / 12 / 100), n = number of months.\n"
     "- A longer tenure lowers the EMI but increases the total interest you pay.\n- Compare the interest rate, processing fee and prepayment charges before choosing a lender."),
    (("credit score", "cibil"),
     "## Credit score\n\n- It ranges from 300 to 900; **750 and above** is generally considered good.\n- Pay EMIs and card bills on time, keep card use below about 30% of the limit, and avoid many loan applications at once.\n"
     "- You can check your own report for free from the credit bureaus a few times a year."),
    (("savings account", "open account", "open a bank", "kyc", "zero balance"),
     "## Opening a savings account\n\n- Carry **Aadhaar**, **PAN**, a photo and an address proof.\n- Many banks allow video KYC online, or you can visit a branch.\n"
     "- Compare minimum balance rules, interest rate and charges. A **zero-balance** account avoids minimum balance fees."),
    (("fixed deposit", "recurring deposit", "fd ", "rd ", "deposit"),
     "## Fixed and recurring deposits\n\n- **FD:** lump sum locked for a fixed time at a fixed rate.\n- **RD:** a fixed amount every month.\n"
     "- Bank deposits are insured up to **\u20B95 lakh per depositor per bank** (DICGC).\n- Breaking an FD early usually costs a small penalty; interest is taxable."),
    (("sip", "mutual fund", "invest"),
     "## SIP and mutual funds\n\n- A **SIP** invests a fixed amount every month in a mutual fund, so you buy more units when prices are low and fewer when high.\n"
     "- Returns are **not guaranteed**; equity funds can fall in the short term, so they suit long goals (5+ years).\n- Check the fund's cost (expense ratio), past consistency and your own risk comfort."),
    (("income tax", "itr", "tax", "gst"),
     "## Income tax basics\n\n- You file an **ITR** each year if your income is above the limit or you have certain transactions.\n- There is a **new** and an **old** tax regime; the new one has lower rates with fewer deductions.\n"
     "- Slabs and limits change often, so check the latest on **incometax.gov.in** or ask a chartered accountant."),
    (("insurance", "term plan", "health cover"),
     "## Insurance\n\n- **Term insurance:** pure life cover for your family if you die; cheap and simple.\n- **Health insurance:** pays hospital bills; buy early and read the waiting periods and exclusions.\n"
     "- Keep insurance and investing separate in most cases."),
    (("budget", "saving", "save money", "emergency fund"),
     "## Budgeting\n\n- A simple split is **50% needs, 30% wants, 20% savings**.\n- Build an **emergency fund** of 3 to 6 months of expenses in a savings account or liquid fund.\n"
     "- Pay yourself first: set up an auto-transfer on salary day."),
    (("scholarship",),
     "## Scholarships\n\n- Start with the **National Scholarship Portal** (scholarships.gov.in) for central and state schemes.\n- Also check your college, state government and private foundations.\n"
     "- Keep income, caste (if applicable) and marksheet documents ready, and watch the deadlines."),
    (("study", "exam", "revision", "prepare", "preparation"),
     "## Study tips\n\n- Make a weekly plan and split topics into small daily targets.\n- Practise past papers under timed conditions and review every mistake.\n"
     "- Revise using active recall (test yourself) instead of only re-reading.\n- Sleep well, especially the night before the exam."),
    (("career", "course", "job", "college"),
     "## Choosing a course or career\n\n- List your interests and strengths, then talk to people working in those fields.\n- Compare the course content, fees, placements and the loan or scholarship options.\n"
     "- Try short online courses or internships before committing to a long one."),
]


def demo_reply(msg: str) -> str:
    """Canned answers used only when no API key is configured (demo mode)."""
    m = msg.lower()
    if CRISIS_RE.search(m):
        return "Please reach out to someone you trust today. You deserve support, and you don't have to handle this alone."
    if FRAUD_RE.search(m):
        return "Stay calm and act fast: block your card or UPI through the bank's helpline or app, change your passwords, and do not share any more OTPs."
    for keys, answer in DEMO_TOPICS:
        if any(re.search(r"\b" + re.escape(k), m) for k in keys):
            return answer + DISCLAIMER + "\n\n*(Demo mode: add an API key for full AI answers.)*"
    if re.search(r"\b(hi|hello|hey)\b", m):
        return "Hello! I'm Passbook. Ask me about banking, money or studies."
    return ("I'm running in **demo mode**, which only has ready-made answers for a few common topics "
            "(UPI, loans and EMI, credit score, deposits, SIP, tax, insurance, budgeting, scholarships, study tips).\n\n"
            "To get AI answers for **any** banking, finance or education question, add your API key "
            "(`GROQ_API_KEY` or `OPENAI_API_KEY`) and restart the app. Open `/status` to check that the key is detected.")


# ---------- per-visitor privacy: each browser gets a random id cookie ----------
def uid() -> str:
    u = request.cookies.get("uid")
    if not u:
        u = getattr(request, "_new_uid", None)
        if not u:
            u = request._new_uid = str(uuid.uuid4())
    return u


@app.after_request
def set_uid_cookie(resp):
    if not request.cookies.get("uid") and getattr(request, "_new_uid", None):
        resp.set_cookie("uid", request._new_uid, max_age=60 * 60 * 24 * 365, httponly=True, samesite="Lax")
    return resp


def owned(history: dict) -> dict:
    me = uid()
    return {k: v for k, v in history.items() if v.get("owner") == me}


# ---------- routes ----------
@app.get("/status")
def status():
    """Diagnostic page: shows what the server sees (never the key itself)."""
    key = API_KEY
    return jsonify(demo_mode=DEMO_MODE, key_found=bool(key), key_length=len(key),
                   key_looks_like=("gsk_" if key.startswith("gsk_") else "other" if key else "none"),
                   base_url=BASE_URL, model=MODEL, demo_mode_env=os.getenv("DEMO_MODE"), web_search=False)


@app.route("/")
def index():
    return render_template("index.html", demo=DEMO_MODE)


@app.post("/api/chat")
def chat():
    body = request.get_json(force=True, silent=True) or {}
    user_text = (body.get("message") or "").strip()[:MAX_INPUT]
    language = str(body.get("language") or "auto")[:30]
    if not user_text:
        return jsonify(error="Empty message"), 400

    owner = uid()
    with _lock:
        history = load_history()
        conv_id = str(body.get("conversation_id") or uuid.uuid4())
        if conv_id in history and history[conv_id].get("owner") != owner:
            conv_id = str(uuid.uuid4())
        conv = history.setdefault(conv_id, {"owner": owner, "title": user_text[:40],
                                            "created": datetime.now().isoformat(timespec="seconds"), "messages": []})
        conv["messages"].append({"role": "user", "content": user_text})
        context = list(conv["messages"][-MAX_TURNS:])

    def event(obj):
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    def generate():
        yield event({"conversation_id": conv_id})
        parts = []
        is_info = bool(INFO_RE.search(user_text)) and not URGENT_RE.search(user_text)
        notice = (CRISIS_NOTE if CRISIS_RE.search(user_text)
                  else FRAUD_NOTE if FRAUD_RE.search(user_text) and not is_info else "")
        if notice:
            parts.append(notice)
            yield event({"delta": notice})
        try:
            if DEMO_MODE:
                import time
                text = demo_reply(user_text)
                for i in range(0, len(text), 4):
                    parts.append(text[i:i + 4])
                    yield event({"delta": text[i:i + 4]})
                    time.sleep(0.02)
            else:
                system = SYSTEM_PROMPT
                if language != "auto":
                    system += f" Reply in {language}."
                extra = {"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}  # keep thinking short
                stream = client.chat.completions.create(
                    model=MODEL, messages=[{"role": "system", "content": system}] + context,
                    temperature=0.3, max_tokens=MAX_TOKENS, stream=True,
                    **({"extra_body": extra} if extra else {}))
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        parts.append(delta)
                        yield event({"delta": delta})
        except Exception:  # bad key, network, rate limit...
            app.logger.exception("Chat request failed")
            yield event({"error": "Could not get a reply right now. Please try again in a moment."})
            return
        conv["messages"].append({"role": "assistant", "content": "".join(parts)})
        with _lock:
            h = load_history()
            h[conv_id] = conv
            save_history(h)
        yield event({"done": True})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/history")
def list_history():
    h = owned(load_history())
    items = [{"id": k, "title": v["title"], "created": v["created"]} for k, v in h.items()]
    return jsonify(sorted(items, key=lambda x: x["created"], reverse=True))


@app.get("/api/history/<conv_id>")
def get_conversation(conv_id):
    conv = owned(load_history()).get(conv_id)
    return (jsonify(conv["messages"]) if conv else (jsonify(error="Not found"), 404))


@app.delete("/api/history/<conv_id>")
def clear_conversation(conv_id):
    with _lock:
        h = load_history()
        if h.get(conv_id, {}).get("owner") == uid():
            h.pop(conv_id)
            save_history(h)
    return jsonify(ok=True)


@app.get("/api/download/<conv_id>")
def download(conv_id):
    conv = owned(load_history()).get(conv_id)
    if not conv:
        return jsonify(error="Not found"), 404
    lines = [f"Passbook transcript - {conv['created']}", "=" * 40]
    for m in conv["messages"]:
        who = "You" if m["role"] == "user" else "Passbook"
        lines.append(f"\n{who}: {m['content']}")
    return Response("\n".join(lines), mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=passbook_chat.txt"})


if __name__ == "__main__":
    print("DEMO MODE (no API key)" if DEMO_MODE else f"Using model {MODEL}")
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
