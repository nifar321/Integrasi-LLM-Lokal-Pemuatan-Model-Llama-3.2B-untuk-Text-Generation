import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import torch
from transformers import pipeline
import sys
import os

# ==========================================================
# 1. INISIALISASI MODEL LLM (Memuat secara lokal)
# ==========================================================

try:
    model_id = "meta-llama/Llama-3.2-1B-Instruct" # Model yang sudah diunduh
    print(f"Memuat model {model_id}. Harap tunggu (Ini mungkin memakan waktu)...")
    
    # Memuat pipeline (Menggunakan model lokal yang sudah di-cache)
    pipe = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    system_message_content = (
        "You are an expert AI and Coding teacher for high school students. "
        "Your task is to provide concise, accurate, and pedagogical answers, "
        "explaining complex concepts using simple analogies and structured format (like bullet points or steps)."
        "Always respond in polite and professional Indonesian language."
    )
    print("✅ Model LLM berhasil dimuat dan siap digunakan.")
    model_load_error = False
except Exception as e:
    pipe = None 
    system_message_content = f"❌ ERROR STARTUP: Model gagal dimuat. Detail: {e}"
    print(f"❌ GAGAL MEMUAT MODEL. Detail: {e}")
    # Tampilkan error box saat startup
    if not 'sys' in sys.modules:
        messagebox.showerror("Error Pemuatan Model", system_message_content)
    model_load_error = True

# ==========================================================
# 2. LOGIKA GENERASI TEKS & EKSTRAKSI RESPONS (PERBAIKAN KRITIS)
# ==========================================================

chat_history_messages = [] 

def extract_and_clean_response(raw_output, user_prompt):
    """
    Fungsi untuk mengekstrak dan membersihkan output string mentah dari pipeline.
    Ini mengatasi masalah struktur output LLM yang kompleks.
    """
    if pipe is None:
        return system_message_content
        
    try:
        # 1. Ambil string teks mentah penuh (full_text) dari output pipeline
        # Asumsi output[0] adalah dictionary dan 'generated_text' adalah list of dicts.
        if isinstance(raw_output, list) and len(raw_output) > 0 and 'generated_text' in raw_output[0]:
            # Ambil elemen terakhir dari generated_text (yang berisi seluruh riwayat chat)
            full_text_list = raw_output[0]['generated_text']
            
            # Ambil konten dari elemen terakhir (yang merupakan respons assistant)
            response_text = full_text_list[-1]['content']
            
        else:
            # Fallback jika struktur list/dict tidak seperti yang diharapkan
            response_text = str(raw_output)

        # 2. Pembersihan Respons: Hapus instruksi sistem/prompt yang diduplikasi
        
        # Penanda khas di akhir riwayat chat Llama/Transformers: '<|eot_id|>'
        if response_text.endswith("<|eot_id|>"):
            response_text = response_text.removesuffix("<|eot_id|>").strip()
            
        # Penanda khas respons Assistant dalam format Llama: 'assistant\n\n'
        separator = "assistant\n\n"
        if separator in response_text:
            response_text = response_text.split(separator)[-1].strip()

        # Hapus tag format chat yang mungkin tersisa
        if response_text.startswith("assistant"):
            response_text = response_text.split("assistant", 1)[-1].strip()
            
        # Hapus sisa-sisa tags jika ada
        response_text = response_text.replace("<<SYS>>", "").replace("<<INST>>", "").replace("<<PENGGUNA>>", "").strip()

        return response_text
        
    except Exception as e:
        # Mengembalikan error yang lebih informatif jika ekstraksi gagal
        return f"❌ ERROR EKSTRAKSI RESPONS: Gagal mendapatkan konten. Detail: {e}"


def generate_text_and_update_gui_thread(prompt):
    """
    Fungsi yang menjalankan pipeline LLM dan memperbarui GUI.
    Dijalankan di thread terpisah (threading) untuk menjaga GUI responsif.
    """
    # Nonaktifkan input saat memproses
    prompt_entry.config(state=tk.DISABLED)
    send_button.config(state=tk.DISABLED, text="Merespons...")
    
    global chat_history_messages
    chat_history_messages.append({"role": "user", "content": prompt})

    # Membuat pesan untuk pipeline (mempertahankan konteks)
    messages_for_llm = [{"role": "system", "content": system_message_content}]
    for msg in chat_history_messages:
        messages_for_llm.append(msg)
    
    generated_text = ""
    try:
        outputs = pipe(
            messages_for_llm,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
        )
        
        # Ekstrak respons menggunakan fungsi yang sudah diperbaiki
        generated_text = extract_and_clean_response(outputs, prompt)
        
        # Tambahkan respons ke riwayat chat internal HANYA jika bukan error
        if not generated_text.startswith("❌"):
            chat_history_messages.append({"role": "assistant", "content": generated_text})
            
    except Exception as e:
        generated_text = f"❌ KONEKSI GAGAL: {e}"
    
    # Perbarui GUI di thread utama Tkinter
    root.after(0, update_gui_after_llm, prompt, generated_text)

def update_gui_after_llm(prompt, generated_text):
    """
    Fungsi untuk memperbarui GUI setelah LLM selesai memproses, 
    dijalankan di thread utama Tkinter.
    """
    # Tampilkan respons Guru AI
    output_text.config(state=tk.NORMAL) 
    
    # Jika ini adalah respons LLM yang valid, tampilkan dengan tag BOT
    if not generated_text.startswith("❌"):
        output_text.insert(tk.END, f"Guru AI: {generated_text}\n\n", 'bot')
    else:
        # Jika ada error dari LLM, tampilkan error dengan tag ERROR
        # Karena prompt sudah ditampilkan sebelumnya, kita hanya perlu menampilkan errornya
        output_text.insert(tk.END, f"{generated_text}\n\n", 'error')

    output_text.see(tk.END)
    output_text.config(state=tk.DISABLED) 

    # Aktifkan kembali input
    prompt_entry.config(state=tk.NORMAL)
    send_button.config(state=tk.NORMAL, text="Kirim Prompt")
    prompt_entry.focus_set()

def on_send_prompt():
    """Memanggil fungsi utama di thread terpisah saat tombol ditekan atau Enter."""
    if model_load_error:
        messagebox.showerror("Error", "Model AI gagal dimuat saat startup. Tidak dapat memproses prompt.")
        return

    prompt = prompt_entry.get("1.0", tk.END).strip()
    prompt_entry.delete("1.0", tk.END) # Bersihkan input
    
    if not prompt:
        return

    # Tampilkan prompt pengguna di area chat (hanya prompt, respons akan menyusul)
    output_text.config(state=tk.NORMAL)
    output_text.insert(tk.END, f"Anda: {prompt}\n", 'user')
    output_text.see(tk.END)
    output_text.config(state=tk.DISABLED)
    
    # Jalankan fungsi LLM di thread terpisah (threading)
    thread = threading.Thread(target=generate_text_and_update_gui_thread, args=(prompt,))
    thread.start()

# ==========================================================
# 3. SETUP TKINTER GUI (ESTETIKA & UX)
# ==========================================================
root = tk.Tk()
root.title("Asisten Guru Koding AI")
root.geometry("700x600")

# Opsi font dan warna yang lebih estetis
FONT_NORMAL = ('Arial', 10)
FONT_BOLD = ('Arial', 10, 'bold')
COLOR_BG = '#F0F2F5' 
COLOR_USER = '#007bff' 
COLOR_BOT = '#28a745' 
COLOR_ERROR = '#dc3545'

root.configure(bg=COLOR_BG)

# Frame untuk output chat
chat_frame = tk.Frame(root, bg=COLOR_BG)
chat_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

output_label = tk.Label(chat_frame, text="Riwayat Obrolan:", font=FONT_BOLD, bg=COLOR_BG)
output_label.pack(pady=(0, 5), anchor='w')

output_text = scrolledtext.ScrolledText(chat_frame, height=15, width=80, font=FONT_NORMAL, 
                                        wrap=tk.WORD, state=tk.DISABLED,
                                        bg='white', fg='black', relief=tk.FLAT, bd=0)
output_text.pack(fill=tk.BOTH, expand=True)

# Konfigurasi tag untuk warna teks (Estetika)
output_text.tag_config('user', foreground=COLOR_USER)
output_text.tag_config('bot', foreground=COLOR_BOT, font=FONT_BOLD)
output_text.tag_config('error', foreground=COLOR_ERROR, font=FONT_BOLD)

# Pesan selamat datang awal
output_text.config(state=tk.NORMAL)
output_text.insert(tk.END, "Selamat datang! Saya Asisten Guru Koding AI.\n", 'bot')
output_text.insert(tk.END, "Tanyakan tentang Pemrograman, AI, atau Etika AI.\n\n", 'bot')
output_text.config(state=tk.DISABLED)


# Frame untuk input prompt
input_frame = tk.Frame(root, bg=COLOR_BG)
input_frame.pack(pady=(0, 10), padx=10, fill=tk.X)

prompt_label = tk.Label(input_frame, text="Prompt Anda:", font=FONT_BOLD, bg=COLOR_BG)
prompt_label.pack(pady=(5, 0), anchor='w')

prompt_entry = tk.Text(input_frame, height=4, width=80, font=FONT_NORMAL, 
                       bg='white', fg='black', relief=tk.GROOVE, bd=1)
prompt_entry.pack(fill=tk.X, expand=True)

# Tombol untuk memicu generasi teks
send_button = tk.Button(input_frame, text="Kirim Prompt", command=on_send_prompt,
                        font=FONT_BOLD, bg='#007bff', fg='white', relief=tk.RAISED, bd=2)
send_button.pack(pady=(10, 0), fill=tk.X)

# Bind tombol Enter ke fungsi pengiriman prompt
prompt_entry.bind('<Return>', lambda event: on_send_prompt())

# Fokuskan ke prompt_entry saat aplikasi dimulai
prompt_entry.focus_set()

# Mulai loop utama GUI
root.mainloop()