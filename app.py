import glob
import os
import re
import time
from datetime import date, datetime
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Sultan-ul-Uloom Admission AI Agent (2026–27)",
    layout="wide",
)

API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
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

raw_pdfs = sorted(glob.glob(os.path.join(KB_DIR, "*.pdf")))
pdf_paths = [
    p for p in raw_pdfs
    if not re.search(r"\(\d+\)\.pdf$", os.path.basename(p))
] or raw_pdfs

img_paths = sorted(
    glob.glob(os.path.join(ASSETS_DIR, "*.png"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.jpg"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.jpeg"))
    + glob.glob(os.path.join(ASSETS_DIR, "*.webp"))
)
avatar_path = img_paths[0] if img_paths else None

INQUIRIES_CSV = "sultan_ul_uloom_inquiries_2026_27.csv"
BOOKINGS_CSV = "sultan_ul_uloom_bookings_2026_27.csv"

def check_age_eligibility(dob_yyyy_mm_dd: str) -> dict:
    cutoff = date(2026, 10, 15)
    dob = datetime.strptime(dob_yyyy_mm_dd, "%Y-%m-%d").date()
    age = cutoff.year - dob.year - ((cutoff.month, cutoff.day) < (dob.month, dob.day))
    mapping = {
        3: "Nursery", 4: "L.K.G", 5: "U.K.G",
        6: "Class I", 7: "Class II", 8: "Class III",
        9: "Class IV", 10: "Class V", 11: "Class VI", 12: "Class VII",
    }
    return {
        "cutoff_date": "2026-10-15",
        "age_on_cutoff": age,
        "eligible_class": mapping.get(age, "Check with Front Office"),
    }

def save_parent_inquiry(parent_name: str, phone: str, branch: str, target_class: str, notes: str = "") -> dict:
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parent_name": parent_name,
        "phone": phone,
        "branch": branch,
        "target_class": target_class,
        "notes": notes,
    }
    df = pd.DataFrame([row])
    df.to_csv(INQUIRIES_CSV, mode="a", header=not os.path.exists(INQUIRIES_CSV), index=False)
    return {"status": "saved", "record": row}

def book_campus_visit(parent_name: str, phone: str, branch: str, preferred_date: str, preferred_slot: str) -> dict:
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
    df.to_csv(BOOKINGS_CSV, mode="a", header=not os.path.exists(BOOKINGS_CSV), index=False)
    return {"status": "booked", "booking": row}

TOOLS_MAP = {
    "check_age_eligibility": check_age_eligibility,
    "save_parent_inquiry": save_parent_inquiry,
    "book_campus_visit": book_campus_visit,
}

SYSTEM_INSTRUCTION = """
You are the Admission AI Agent for Sultan-ul-Uloom Public / High School (2026-27).
Answer strictly using the uploaded PDFs for fees, rules, dates, transport, and documents.
Use tools for age eligibility (DOB), saving inquiries, or booking campus visits.
If something is not in the documents, direct parents to the school office.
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

col_left, col_right = st.columns([1, 3])

with col_left:
    if avatar_path:
        st.image(avatar_path, caption="Admission Assistant", use_container_width=True)
    st.markdown("### Sultan-ul-Uloom (2026–27)")
    st.write(f"PDFs loaded: **{len(uploaded_files)}**")

with col_right:
    st.title("Admission AI Agent")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Fee, documents, age eligibility, ya campus visit ke baare mein poochein...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        contents = [*uploaded_files]
        for m in st.session_state.messages[:-1]:
            contents.append(f"{m['role'].capitalize()}: {m['content']}")
        contents.append(prompt)

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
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
                        types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
                    )
                    reply = followup.text
                else:
                    reply = res.text

                st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})
