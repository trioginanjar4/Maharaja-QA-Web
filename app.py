import os
# --- SOLUSI ERROR OMP #15 ---
# Baris ini mengizinkan library untuk jalan berbarengan tanpa crash
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import streamlit as st
import torch
import faiss
import numpy as np
import wikipedia
import time
from transformers import AutoTokenizer, AutoModel

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Maharaja QA System", layout="wide")

# --- 1. MEMUAT MODEL (CACHED) ---
# Fungsi ini diberi dekorator cache agar model tidak diload ulang setiap kali klik tombol
@st.cache_resource
def load_model():
    model_name = "indobenchmark/indobert-base-p1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    return tokenizer, model

# --- 2. KELAS UTAMA SISTEM (BACKEND) ---
class QASystem:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model
        self.index = None
        self.passages = []

    def get_embedding(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].numpy()

    def process_document(self, text, max_length=250):
        """
        Memecah teks menjadi passage kecil (Chunking).
        Sesuai jurnal: Panjang maksimal 250 karakter[cite: 146].
        """
        words = text.split()
        self.passages = []
        current_passage = []
        current_length = 0

        for word in words:
            # Estimasi panjang dengan spasi (+1)
            if current_length + len(word) + 1 <= max_length:
                current_passage.append(word)
                current_length += len(word) + 1
            else:
                self.passages.append(" ".join(current_passage))
                current_passage = [word]
                current_length = len(word) + 1
        
        if current_passage:
            self.passages.append(" ".join(current_passage))
        
        # Indexing ke FAISS
        if self.passages:
            embeddings = [self.get_embedding(p) for p in self.passages]
            emb_np = np.vstack(embeddings)
            
            # Menggunakan Euclidean Distance (L2) sesuai Jurnal [cite: 143]
            d = 768 
            self.index = faiss.IndexFlatL2(d) 
            self.index.add(emb_np)
            return True
        return False

    def search(self, query, k=3):
        if not self.index:
            return []
        q_vec = self.get_embedding(query)
        distances, indices = self.index.search(q_vec, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "rank": i+1,
                "score": distances[0][i],
                "text": self.passages[idx]
            })
        return results

# --- 3. LOGIKA APLIKASI UTAMA (FRONTEND) ---

# Inisialisasi State (Agar data tidak hilang saat refresh interaksi)
if "qa_system" not in st.session_state:
    st.session_state.qa_system = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "data_ready" not in st.session_state:
    st.session_state.data_ready = False

# Load Model di awal
tokenizer, model = load_model()

# --- SIDEBAR: PENGATURAN DATA ---
with st.sidebar:
    st.header("📚 Pusat Pengetahuan")
    st.markdown("Atur topik apa yang ingin dipelajari oleh AI.")
    
    # Input Topik Wikipedia
    input_topik = st.text_area("Masukkan Topik (pisahkan dengan koma):", 
                               value="Indonesia, Sejarah Indonesia, Soekarno, Candi Borobudur, Rendang")
    
    if st.button("Download & Pelajari Data"):
        st.session_state.data_ready = False # Reset status
        
        # Inisialisasi sistem baru
        system = QASystem(tokenizer, model)
        
        # Proses Download
        topik_list = [t.strip() for t in input_topik.split(",")]
        full_text = ""
        wikipedia.set_lang("id")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, topik in enumerate(topik_list):
            status_text.text(f"Mengunduh artikel: {topik}...")
            try:
                page = wikipedia.page(topik, auto_suggest=False)
                content = page.content.split("== Referensi ==")[0]
                full_text += content + " "
            except Exception as e:
                st.warning(f"Gagal mengunduh '{topik}': {e}")
            
            progress_bar.progress((i + 1) / len(topik_list))
            
        status_text.text("Memproses Embedding (AI sedang membaca)...")
        
        # Proses Embedding
        start_time = time.time()
        sukses = system.process_document(full_text, max_length=250)
        end_time = time.time()
        
        if sukses:
            st.session_state.qa_system = system
            st.session_state.data_ready = True
            st.success(f"Selesai! {len(system.passages)} passage dipelajari dalam {end_time-start_time:.2f} detik.")
        else:
            st.error("Gagal memproses data. Pastikan topik valid.")

    st.markdown("---")
    if st.session_state.data_ready:
        st.info("✅ AI Siap Menjawab")
    else:
        st.warning("⚠️ Data belum dimuat")

# --- AREA CHAT UTAMA ---
st.title("🤖 Maharaja AI Assistant")
st.caption("Sistem Passage Retrieval berbasis IndoBERT & FAISS")

# Menampilkan riwayat chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input Chat User
if prompt := st.chat_input("Ajukan pertanyaan Anda di sini..."):
    # 1. Tampilkan pertanyaan user
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Proses Jawaban
    if not st.session_state.data_ready:
        response = "Maaf, Maharaja. Tolong tekan tombol **'Download & Pelajari Data'** di menu sebelah kiri terlebih dahulu."
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Sedang mencari jawaban di database..."):
                results = st.session_state.qa_system.search(prompt, k=3)
                
                if results:
                    # Ambil jawaban terbaik (Rank 1)
                    best_answer = results[0]['text']
                    score = results[0]['score']
                    
                    # Format jawaban agar terlihat bagus
                    response_md = f"**Jawaban Utama:**\n\n{best_answer}\n\n"
                    response_md += f"*(Tingkat Kecocokan/Jarak L2: {score:.4f})*\n\n"
                    
                    # Opsional: Tampilkan referensi lain
                    with st.expander("Lihat referensi passage lain"):
                        for res in results:
                            st.markdown(f"- **Rank {res['rank']} ({res['score']:.4f})**: {res['text']}")
                else:
                    response_md = "Maaf, saya tidak menemukan informasi yang relevan dalam database saat ini."

                st.markdown(response_md)
        
        # Simpan jawaban ke history
        st.session_state.messages.append({"role": "assistant", "content": response_md})