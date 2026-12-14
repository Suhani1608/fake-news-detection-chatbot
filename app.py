from pathlib import Path
import streamlit as st

from src.classifier import load_classifier, predict_claim
from src.news_archive import fetch_and_search, search_archive

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Fake News Detection Chatbot",
    page_icon="📰",
    layout="wide",
)

st.title("📰 AI Fake News Detection Chatbot")
st.caption(
    "Combines a text classifier baseline with live GNews lookups and your local SQLite news archive."
)

st.warning(
    "**Screening Tool Disclaimer:** Automated text scoring and recent news lookups help spot "
    "red flags and check coverage—they do not act as a definitive truth oracle. Always verify "
    "claims with primary or reputable sources."
)

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    fetch_live = st.checkbox("Fetch live GNews articles on each check", value=True)
    max_results = st.slider("Live articles to fetch", min_value=1, max_value=10, value=5)
    search_term = st.text_input(
        "Optional news search keyword",
        placeholder="Leave blank to use your message/claim",
    )

    st.markdown("---")
    st.subheader("Sample Claims to Try")
    samples = [
        "Scientists publish peer-reviewed study on solar panel efficiency",
        "SHOCKING SECRET CURE doctors hide to keep you sick forever—share now!!!",
        "Central bank holds interest rates steady after quarterly inflation report",
    ]
    selected_sample = st.selectbox("Pick a sample claim", [""] + samples)

# Load classifier once per session
if "classifier" not in st.session_state:
    st.session_state.classifier = load_classifier()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Paste a headline, claim, or topic below. I will run the classifier score "
                "(if trained) and search live GNews + your local SQLite archive for related articles."
            ),
        }
    ]

# Render existing conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Enter a headline, claim, or topic to check...")
if not prompt and selected_sample:
    if st.button("Run Selected Sample Claim"):
        prompt = selected_sample

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    query = search_term.strip() or prompt
    prediction = predict_claim(prompt, st.session_state.classifier)

    news_status = ""
    archive_matches = []
    try:
        if fetch_live:
            res = fetch_and_search(query=query, max_results=max_results)
            archive_matches = res["archive_matches"]
            news_status = (
                f"Fetched **{res['fetched_count']}** live article(s), "
                f"saved **{res['newly_saved']}** new record(s) to SQLite."
            )
        else:
            archive_matches = search_archive(query=query, limit=10)
            news_status = "Searched local SQLite archive only (live fetch off)."
    except Exception as exc:
        archive_matches = search_archive(query=query, limit=10)
        news_status = f"Live fetch error ({exc}). Showing local SQLite matches only."

    lines = [
        f"**Classifier Assessment:** `{prediction['label']}` ({prediction['confidence']}%)",
        f"*{prediction['note']}*",
        f"**News & Archive Check (`{query}`):** {news_status}",
    ]

    if archive_matches:
        lines.append("**Matching Articles (Recent & Archived):**")
        for art in archive_matches[:5]:
            pub = art.get("published_at") or "Date unknown"
            src = art.get("source") or "Unknown source"
            title = art.get("title") or "Untitled"
            url = art.get("url") or ""
            if url:
                lines.append(f"- [{pub}] **({src})** [{title}]({url})")
            else:
                lines.append(f"- [{pub}] **({src})** {title}")
    else:
        lines.append("No matching articles found yet in live results or your SQLite archive.")

    reply = "\n\n".join(lines)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)