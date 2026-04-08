import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import subprocess
import time

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Brain of Dev", layout="wide")

# ---------------- PREMIUM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0b0f19;
}
.main {
    background: linear-gradient(180deg, #0b0f19 0%, #0f172a 100%);
}
h1 {
    text-align: center;
    font-weight: 600;
    color: #e2e8f0;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 20px;
}
.chat-container {
    max-width: 800px;
    margin: auto;
}
.user-msg {
    background: #1e293b;
    padding: 12px;
    border-radius: 12px;
    margin: 10px 0;
    color: #e2e8f0;
}
.bot-msg {
    background: #020617;
    padding: 14px;
    border-radius: 12px;
    margin: 10px 0;
    border: 1px solid #1e293b;
    color: #e2e8f0;
}
.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<h1>🧠 Brain of Dev</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Your Personal AI Memory</div>", unsafe_allow_html=True)

# ---------------- INIT ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./my_db")
collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"}
)

# ---------------- MEMORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- LLM ----------------
def ask_llm(context, query):
    prompt = f"""
You are a personal AI brain.

STRICT RULES:
- Answer ONLY from context
- If no info → say "No data found"
- Keep answer short and clear

Context:
{context}

User:
{query}

Answer:
"""
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt.encode(),
        stdout=subprocess.PIPE
    )
    return result.stdout.decode()

# ---------------- CHAT DISPLAY ----------------
st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- INPUT ----------------
query = st.chat_input("Ask your brain...")

# ---------------- PROCESS ----------------
if query:
    st.session_state.messages.append({"role": "user", "content": query})

    # -------- SEARCH --------
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=15
    )

    documents = results["documents"][0]

    # -------- FILTER --------
    filtered_docs = []
    for doc in documents:
        if any(word in doc.lower() for word in query.lower().split()):
            filtered_docs.append(doc)

    if len(filtered_docs) == 0:
        filtered_docs = documents

    context = "\n".join(filtered_docs[:10])

    # -------- LLM --------
    raw_answer = ask_llm(context, query)

    # -------- STREAM EFFECT --------
    response = ""
    placeholder = st.empty()

    for char in raw_answer:
        response += char
        placeholder.markdown(
            f"<div class='bot-msg'>{response}</div>",
            unsafe_allow_html=True
        )
        time.sleep(0.01)

    st.session_state.messages.append({"role": "assistant", "content": raw_answer})

# ---------------- FOOTER ----------------
st.markdown("<div class='footer'>Brain of Dev • Local AI • Private</div>", unsafe_allow_html=True)