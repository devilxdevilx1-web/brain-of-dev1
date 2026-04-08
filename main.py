import os
import hashlib
import chromadb
import subprocess
import csv
import email
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from PIL import Image
import pytesseract

# ---------------- SETUP ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./my_db")
collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"}
)

folder = "data"

# ---------------- CHUNKING ----------------
def split_text(text, size=300, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i+size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# ---------------- HASH ----------------
def get_file_hash(text):
    return hashlib.md5(text.encode()).hexdigest()

# ---------------- READERS ----------------
def read_txt(path):
    print("📄 Reading TXT:", path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except:
        with open(path, "r", encoding="latin-1") as f:
            text = f.read()

    print("🧠 CLEAN TEXT:\n", text[:200])
    return text

def read_pdf(path):
    text = ""
    reader = PdfReader(path)
    for page in reader.pages:
        try:
            text += page.extract_text() + "\n"
        except:
            continue
    return text

def read_image(path):
    print("📸 Reading image:", path)
    try:
        img = Image.open(path)
        img = img.convert("L")
        img = img.resize((img.width * 2, img.height * 2))
        img = img.point(lambda x: 0 if x < 160 else 255)

        text = pytesseract.image_to_string(img, config="--psm 6")

        print("🧠 OCR OUTPUT:\n", text[:200])
        return text
    except Exception as e:
        print("❌ OCR Error:", e)
        return ""

def read_eml(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        msg = email.message_from_file(f)

    text = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    text += payload.decode(errors="ignore")
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            text += payload.decode(errors="ignore")

    return text

def read_csv(path):
    text = ""
    with open(path, newline='', encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            text += " ".join(row) + "\n"
    return text

# ---------------- LOAD EXISTING ----------------
existing_hashes = set()

try:
    existing_data = collection.get(include=["metadatas"])
    for meta in existing_data["metadatas"]:
        if "file_hash" in meta:
            existing_hashes.add(meta["file_hash"])
except:
    pass

# ---------------- LOAD + STORE ----------------
all_chunks = []
all_sources = []
all_hashes = []

print("\n🔍 SCANNING DATA FOLDER...\n")

for filename in os.listdir(folder):

    print("➡️ Checking file:", filename)
    path = os.path.join(folder, filename)

    if filename.lower().endswith(".txt"):
        text = read_txt(path)

    elif filename.lower().endswith(".pdf"):
        text = read_pdf(path)

    elif filename.lower().endswith((".png", ".jpg", ".jpeg")):
        text = read_image(path)

    elif filename.lower().endswith(".eml"):
        text = read_eml(path)

    elif filename.lower().endswith(".csv"):
        text = read_csv(path)

    else:
        print("⏭️ Skipped:", filename)
        continue

    if not text.strip():
        print("⚠️ No usable text:", filename)
        continue

    file_hash = get_file_hash(text)

    if file_hash in existing_hashes:
        print("⚡ Already indexed:", filename)
        continue

    print("✅ Processing:", filename)

    chunks = split_text(text)

    for chunk in chunks:
        all_chunks.append(chunk)
        all_sources.append(filename)
        all_hashes.append(file_hash)

# -------- STORE --------
if len(all_chunks) > 0:
    embeddings = model.encode(all_chunks).tolist()

    ids = [f"id_{i}" for i in range(len(all_chunks))]
    metadatas = [
        {"source": all_sources[i], "file_hash": all_hashes[i]}
        for i in range(len(all_chunks))
    ]

    collection.add(
        ids=ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"\n🚀 Added {len(set(all_sources))} new file(s)")
else:
    print("\n⚡ No new data added")

# ---------------- LLM ----------------
def ask_llm(context, query):
    prompt = f"""
You are analyzing WhatsApp chats.

STRICT RULES:
- Answer ONLY from context
- If no clear info → say "No data found"
- DO NOT guess or hallucinate

Task:
Find what was discussed with the person/number.

Context:
{context}

Question:
{query}

Answer clearly:
"""
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt.encode(),
        stdout=subprocess.PIPE
    )
    return result.stdout.decode()

# ---------------- SEARCH LOOP ----------------
while True:
    query = input("\nSearch (type 'exit'): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=15   # 🔥 more context
    )

    documents = results["documents"][0]
    sources = results["metadatas"][0]

    # 🔥 FILTER RELEVANT TEXT
    filtered_docs = []

    for doc in documents:
        if any(word in doc for word in query.split()):
            filtered_docs.append(doc)

    if len(filtered_docs) == 0:
        filtered_docs = documents

    context = "\n".join(filtered_docs[:10])

    answer = ask_llm(context, query)

    print("\n==============================")
    print("🧠 AI ANSWER:\n")
    print(answer)

    print("\n📄 SOURCES:")
    for i in range(len(sources)):
        print(f"{i+1}.", sources[i]["source"])

    print("==============================")