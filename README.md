# TrashNet MobileNetV2 — Klasifikasi Citra Sampah

Klasifikasi 6 kelas sampah (cardboard, glass, metal, paper, plastic, trash)
menggunakan MobileNetV2 fine-tune pada dataset TrashNet (2.527 citra).

## Hasil

| Evaluasi | Akurasi | Macro-F1 | Catatan |
|---|---:|---:|---|
| Test set held-out | 83,95% | — | angka utama, dilaporkan di laporan |
| Data penuh (in-sample) | 92,24% | 0,9110 | upper bound optimistis; bukan klaim kinerja umum |

Selisih 8,3 poin = generalisasi gap. Metrik per kelas pada data penuh:
cardboard F1 0,961 - paper 0,941 - glass 0,920 - metal 0,913 - plastic 0,910 - trash 0,821.

## Batasan

- trash (n=137) adalah kategori catch-all: precision 0,752, terendah dari semua kelas.
  Semua objek ambigu jatuh ke sini. Bukan sekadar soal ketidakseimbangan kelas.
- Triad metal/glass/plastic menyumbang 46% error (kemasan mengilap sulit dibedakan).
- Akurasi 92,24% dihitung pada data yang juga dipakai melatih model.

## Menjalankan

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py
    python eval.py

Dataset tidak disertakan dalam repo. Unduh TrashNet (6 kelas, 2.527 citra) lalu
set variabel lingkungan TRASHNET_DIR ke folder induk yang berisi subfolder kelas.

## Struktur

- app.py — Streamlit UI (unggah citra, prediksi + probabilitas)
- eval.py — evaluasi pada seluruh dataset, menghasilkan confusion_matrix.csv
- models/mobilenetv2_trashnet.keras — model (input 128x128 RGB)
- models/classes.json — urutan label

## Demo

Aplikasi: https://trashnet-mobilenetv2-mvrpenebyvxzw8ws476pts.streamlit.app

Catatan: aplikasi tidur setelah periode idle; pembukaan pertama dapat memerlukan ~30-60 detik.
