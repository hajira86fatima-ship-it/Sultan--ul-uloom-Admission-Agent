import glob
import json
import os
import time
import urllib.request
from datetime import date, datetime
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Sultan-ul-Uloom Admission AI Agent (2026–27)",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #FAF7F2;
            color: #16221D;
        }
        .su-hero {
            background: linear-gradient(135deg, #0F3D2E 0%, #1B5E46 100%);
            color: #FAF7F2;
            padding: 22px 26px;
            border-radius: 18px;
            border: 1.5px solid #C8A96A;
            margin-bottom: 16px;
            box-shadow: 0 8px 24px rgba(15, 61, 46, 0.12);
        }
        .su-hero h1 {
            margin: 0 0 6px 0;
            font-size: 1.8rem;
            color: #FAF7F2;
            letter-spacing: 0.2px;
        }
        .su-hero p {
            margin: 0;
            color: #F2E4C4;
            font-size: 0.96rem;
        }
        .su-card {
            background: #FFFFFF;
            border: 1px solid #E5D9C3;
            border-radius: 16px;
            padding: 16px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(22, 34, 29, 0.05);
        }
        .su-pill {
            display: inline-block;
            background: #F4ECE0;
            color: #0F3D2E;
            border: 1px solid #C8A96A;
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-right: 6px;
            margin-bottom: 6px;
        }
        .su-kpi {
            background: #FFFFFF;
            border-left: 4px solid #C8A96A;
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
N8N_WEBHOOK_URL = st.secrets.get("N8N_WEBHOOK_URL", os.getenv("N8N_WEBHOOK_URL", ""))

if not API_KEY:
    st.error("GEMINI_API_KEY missing. Streamlit Cloud -> Settings -> Secrets mein add karein.")
    st.stop()

client = genai.Client(api_key=API_KEY)

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash",
    "gemini-3-pro",
]


def generate_with_fallback(contents, config):
    last_err = None
    for model_name in MODEL_CANDIDATES:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            last_err = e
            continue
    raise last_err


KB_DIR = "knowledge_base" if os.path.isdir("knowledge_base") else "."
ASSETS_DIR = "assets" if os.path.isdir("assets") else "."

pdf_paths = sorted(glob.glob(os.path.join(KB_DIR, "*.pdf")))

img_paths = sorted(
    glob.glob(os.path.join(ASSETS_DIR, "*.png"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.jpg"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.jpeg"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.webp"))
)
avatar_path = img_paths[0] if img_paths else None

INQUIRIES_CSV = "sultan_ul_uloom_inquiries_2026_27.csv"
BOOKINGS_CSV = "sultan_ul_uloom_bookings_2026_27.csv"


def post_to_n8n(event_type: str, payload: dict) -> bool:
    if not N8N_WEBHOOK_URL:
        return False
    try:
        body = json.dumps({"event_type": event_type, "data": payload}).encode("utf-8")
        req = urllib.request.Request(
            N8N_WEBHOOK_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def check_age_eligibility(dob_yyyy_mm_dd: str) -> dict:
    cutoff = date(2026, 10, 15)
    dob = datetime.strptime(dob_yyyy_mm_dd, "%Y-%m-%d").date()
    age = cutoff.year - dob.year - ((cutoff.month, cutoff.day) < (dob.month, dob.day))
    mapping = {
        3: "Nursery",
        4: "L.K.G",
        5: "U.K.G",
        6: "Class I",
        7: "Class II",
        8: "Class III",
        9: "Class IV",
        10: "Class V",
        11: "Class VI",
        12: "Class VII",
    }
    return {
        "cutoff_date": "2026-10-15",
        "age_on_cutoff": age,
        "eligible_class": mapping.get(age, "Check with Front Office"),
    }


def save_parent_inquiry(
    parent_name: str,
    phone: str,
    branch: str,
    target_class: str,
    notes: str = "",
) -> dict:
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parent_name": parent_name,
        "phone": phone,
        "branch": branch,
        "target_class": target_class,
        "notes": notes,
    }
    df = pd.DataFrame([row])
    df.to_csv(
        INQUIRIES_CSV,
        mode="a",
        header=not os.path.exists(INQUIRIES_CSV),
        index=False,
    )
    synced = post_to_n8n("parent_inquiry", row)
    return {"status": "saved", "n8n_synced": synced, "record": row}


def book_campus_visit(
    parent_name: str,
    phone: str,
    branch: str,
    preferred_date: str,
    preferred_slot: str,
) -> dict:
    row = {
        "booking_id": f"SU-{datetime.now().strftime('%H%M%S')}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parent_name": parent_name,
        "phone": phone,
        "branch": branch,
        "preferred_date": preferred_date,
        "preferred_slot": preferred_slot,
    }
    df = pd.DataFrame([row])
    df.to_csv(
        BOOKINGS_CSV,
        mode="a",
        header=not os.path.exists(BOOKINGS_CSV),
        index=False,
    )
    synced = post_to_n8n("campus_visit_booking", row)
    return {"status": "booked", "n8n_synced": synced, "booking": row}


TOOLS_MAP = {
    "check_age_eligibility": check_age_eligibility,
    "save_parent_inquiry": save_parent_inquiry,
    "book_campus_visit": book_campus_visit,
}

BASE_SYSTEM_INSTRUCTION = """
You are the Admission AI Agent for Sultan-ul-Uloom Public / High School (2026-27).
Answer strictly using the uploaded PDFs for fees, rules, dates, transport, uniform, books, and documents.
Use tools for age eligibility (DOB), saving inquiries, or booking campus visits.
Always mention which PDF document(s) support your answer whenever possible.
If something is not in the documents, politely direct parents to the school office.
"""


@st.cache_resource(show_spinner="Uploading admission PDFs...")
def load_gemini_pdfs(paths: tuple[str, ...]):
    uploaded = []
    for p in paths:
        f = client.files.upload(file=p)
        while getattr(f, "state", None) and str(f.state).endswith("PROCESSING"):
            time.sleep(1)
            f = client.files.get(name=f.name)
        uploaded.append(f)
    return uploaded


uploaded_files = load_gemini_pdfs(tuple(pdf_paths))

if "messages" not in st.session_state:
    st.session_state.messages = []

col_left, col_right = st.columns([1, 3], gap="large")

with col_left:
    st.markdown('<div class="su-card">', unsafe_allow_html=True)
    if avatar_path:
        st.image(avatar_path, caption="Admission Assistant", width="stretch")
    st.markdown("### Sultan-ul-Uloom (2026–27)")
    st.markdown(
        f'<span class="su-pill">PDFs loaded: {len(uploaded_files)}</span>'
        f'<span class="su-pill">{"n8n Connected" if N8N_WEBHOOK_URL else "CSV Mode"}</span>',
        unsafe_allow_html=True,
    )
    lang_mode = st.selectbox(
        "Response Style / Language",
        ["Hinglish (Warm & Clear)", "English (Formal)", "Telugu Greeting + English"],
    )
    with st.expander("Loaded PDFs list", expanded=False):
        for p in pdf_paths:
            st.caption(f"• {os.path.basename(p)}")

    summary_text = "\n\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages
    ) or "No conversation yet."
    st.download_button(
        "Download Chat Summary",
        data=summary_text,
        file_name="sultan_ul_uloom_admission_summary.txt",
        mime="text/plain",
        width="stretch",
    )
    if st.button("Clear Chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown(
        """
        <div class="su-hero">
            <h1>Sultan-ul-Uloom Admission AI Agent</h1>
            <p>2026–27 Admissions Desk • 8 Verified PDFs • Age Eligibility, Fee Rules, Transport, Uniform & Campus Visits</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_tools = st.tabs(["💬 Admission Assistant", "📋 Quick Eligibility & Visit Desk"])

    with tab_chat:
        quick_prompts = [
            "Fee structure aur payment policy kya hai?",
            "Admission ke liye kaunse documents chahiye?",
            "Transport routes aur timings bataiye.",
            "Uniform, books aur academic calendar ki details dein.",
        ]
        q_cols = st.columns(2)
        selected_quick = None
        for idx, q in enumerate(quick_prompts):
            with q_cols[idx % 2]:
                if st.button(q, key=f"quick_{idx}", width="stretch"):
                    selected_quick = q

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_prompt = st.chat_input("Fee, documents, age eligibility, ya campus visit ke baare mein poochein...")
        prompt = selected_quick or typed_prompt

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            style_note = {
                "Hinglish (Warm & Clear)": "Respond in polite, clear Hinglish.",
                "English (Formal)": "Respond in clear, formal English.",
                "Telugu Greeting + English": "Start with a warm Telugu greeting (Namaskaram), then answer clearly in English.",
            }[lang_mode]

            contents = [*uploaded_files]
            for m in st.session_state.messages[:-1]:
                contents.append(f"{m['role'].capitalize()}: {m['content']}")
            contents.append(prompt)

            config = types.GenerateContentConfig(
                system_instruction=f"{BASE_SYSTEM_INSTRUCTION}\n{style_note}",
                tools=[check_age_eligibility, save_parent_inquiry, book_campus_visit],
            )

            with st.chat_message("assistant"):
                with st.spinner("Soch raha hoon..."):
                    res = generate_with_fallback(contents, config)
                    calls = getattr(res, "function_calls", None) or []
                    if calls:
                        tool_results = []
                        for call in calls:
                            fn = TOOLS_MAP.get(call.name)
                            args = dict(call.args or {})
                            out = fn(**args) if fn else {"error": "Unknown tool"}
                            tool_results.append(f"[{call.name} -> {out}]")
                        followup = generate_with_fallback(
                            [
                                *contents,
                                "Tool results:\n" + "\n".join(tool_results),
                                "Parent ko clear aur polite jawab do.",
                            ],
                            types.GenerateContentConfig(
                                system_instruction=f"{BASE_SYSTEM_INSTRUCTION}\n{style_note}"
                            ),
                        )
                        reply = followup.text
                    else:
                        reply = res.text

                    st.markdown(reply)

            st.session_state.messages.append({"role": "assistant", "content": reply})

    with tab_tools:
        st.markdown('<div class="su-card">', unsafe_allow_html=True)
        st.subheader("Age Eligibility Checker (Cutoff: 2026-10-15)")
        dob_val = st.date_input("Child Date of Birth", value=date(2020, 5, 1))
        if st.button("Check Eligible Class"):
            res_age = check_age_eligibility(dob_val.isoformat())
            st.success(
                f"Age on 2026-10-15: **{res_age['age_on_cutoff']}** | "
                f"Eligible Class: **{res_age['eligible_class']}**"
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="su-card">', unsafe_allow_html=True)
        st.subheader("Book Campus Visit / Save Inquiry")
        with st.form("visit_form"):
            parent_name = st.text_input("Parent Name")
            phone = st.text_input("Phone Number")
            branch = st.selectbox("Branch / Campus", ["Main Campus", "City Branch"])
            target_class = st.text_input("Target Class", value="Class I")
            visit_date = st.date_input("Preferred Visit Date", value=date(2026, 12, 24))
            slot = st.selectbox("Preferred Slot", ["10:00 AM - 11:30 AM", "12:00 PM - 01:30 PM", "02:30 PM - 04:00 PM"])
            submitted = st.form_submit_button("Confirm Campus Visit")
            if submitted and parent_name and phone:
                save_parent_inquiry(parent_name, phone, branch, target_class, f"Visit slot: {slot}")
                booking = book_campus_visit(parent_name, phone, branch, visit_date.isoformat(), slot)
                st.success(f"Booking confirmed! ID: **{booking['booking']['booking_id']}**")
        st.markdown("</div>", unsafe_allow_html=True)
