import streamlit as st
import requests

try:
    import fitz
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

st.set_page_config(page_title="DocChat AI", page_icon="🤖", layout="wide")

API_URL = "http://localhost:8000"


def read_file(uploaded):
    if uploaded.name.lower().endswith(".pdf"):
        if not PDF_SUPPORT:
            st.warning("Install pymupdf for PDF support: uv add pymupdf")
            return ""
        try:
            doc = fitz.open(stream=uploaded.read(), filetype="pdf")
            return "\n".join(p.get_text() for p in doc)
        except Exception as e:
            st.error(f"Failed to read PDF: {e}")
            return ""
    try:
        return uploaded.read().decode("utf-8")
    except UnicodeDecodeError:
        st.error("File must be UTF-8 encoded.")
        return ""


def get_api_status():
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


with st.sidebar:
    st.header("Document Context")

    accept_types = ["txt", "pdf"] if PDF_SUPPORT else ["txt"]
    uploaded = st.file_uploader("Upload a document", type=accept_types)

    document_content = ""
    if uploaded:
        document_content = read_file(uploaded)
        if document_content:
            st.success(f"Loaded: {uploaded.name} ({len(document_content):,} chars)")
            with st.expander("Preview"):
                st.text(document_content[:500] + "...")
    else:
        document_content = st.text_area("Or paste text here:", height=180)

    st.divider()
    st.subheader("Settings")

    status = get_api_status()
    if status is None:
        st.error("API Offline - start with: uv run uvicorn api:app --port 8000")
    elif not status.get("model_loaded"):
        st.warning("API Online - model loading...")
    else:
        ft_label = "fine-tuned" if status.get("fine_tuned") else "base model"
        st.success(f"API Ready ({status['device'].upper()}, {ft_label})")

    mode = st.radio("Mode", ["Document Q&A", "Toxicity Check"])
    st.caption("All inference runs locally on your machine.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("DocChat AI")
st.caption("Fine-tuned TinyLlama for document Q&A and toxicity detection")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

hint = "Ask about the document..." if mode == "Document Q&A" else "Enter text to check toxicity..."
if user_input := st.chat_input(hint):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if mode == "Document Q&A":
            if not document_content.strip():
                reply = "Please upload a document or paste text in the sidebar first."
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                with st.spinner("Thinking..."):
                    try:
                        r = requests.post(
                            f"{API_URL}/ask",
                            json={"document": document_content, "question": user_input},
                            timeout=300,
                        )
                        if r.status_code == 200:
                            answer = r.json()["answer"]
                            st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                        elif r.status_code == 503:
                            st.warning("Model is still loading, please retry.")
                        else:
                            st.error(f"Error {r.status_code}: {r.text[:200]}")
                    except requests.exceptions.Timeout:
                        st.error("Request timed out. The model is slow on CPU - try a shorter question.")
                    except requests.exceptions.ConnectionError:
                        st.error("Cannot connect to API. Is the backend running?")
                    except Exception as e:
                        st.error(f"Unexpected error: {e}")
        else:
            with st.spinner("Checking..."):
                try:
                    r = requests.post(
                        f"{API_URL}/predict",
                        json={"comment": user_input},
                        timeout=30,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        color = "red" if data["label"] == "toxic" else "green"
                        reply = (
                            f"**Verdict:** :{color}[{data['label'].upper()}]\n\n"
                            f"**Details:** {data['explanation']}"
                        )
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    elif r.status_code == 503:
                        st.warning("Model is still loading, please retry.")
                    else:
                        st.error(f"Error {r.status_code}: {r.text[:200]}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API. Is the backend running?")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")
