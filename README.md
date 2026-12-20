# Stabilitas Weighted dan Preemptive Goal Programming terhadap Variasi Kapasitas Kapal Wisata Gili Matra, Lombok Utara

Kode dan data pendukung artikel serta poster Riset Operasi 1 (Topik T4 Goal Programming),
Program Studi Matematika, FMIPA Universitas Mataram.

## Isi repositori

| File | Keterangan |
|---|---|
| `main.py` | Model goal programming bilangan bulat; metode Weighting dan Lexicographic; 11 skenario kapasitas; uji sensitivitas; gambar |
| `requirements.txt` | Pustaka Python yang dibutuhkan |
| `hasil/` | Keluaran `main.py` (CSV dan PNG) |

## Cara menjalankan

```bash
pip install -r requirements.txt
python main.py
```

Atau di Google Colab: unggah `main.py`, lalu jalankan `!python main.py`.

Model bersifat deterministik (tanpa benih acak), sehingga hasil selalu sama setiap dijalankan.

## Keluaran (folder `hasil/`)

| File | Isi |
|---|---|
| `data_parameter.csv` | Parameter model beserta sumber dan label (nyata / asumsi / dihitung) |
| `hasil_skenario.csv` | 22 penyelesaian (11 skenario kapasitas × 2 metode) |
| `ringkasan_stabilitas.csv` | E minimum, maksimum, rata-rata, rentang R, dan λ maksimum |
| `sensitivitas.csv` | Uji bobot, urutan prioritas, batas terumbu D_i, θ, dan ρ |
| `sensitivitas_rinci.csv` | Solusi lengkap uji Weighting 5:3:2 dan Lexicographic G1 ≻ G3 ≻ G2 |
| `gambar1_E_vs_delta.png` | Gambar 1: total deviasi E terhadap perubahan kapasitas |
| `gambar2_kursi.png` | Gambar 2: kursi terpakai dibandingkan kapasitas tersedia |

## Hasil utama

Pada perubahan kapasitas armada −20% hingga +20%, metode Weighting dan Lexicographic menghasilkan
solusi identik (441 peserta snorkeling, 490 penyelam per hari; E = 0,674; R = 0). Pembatas aktif
adalah daya dukung terumbu Gili Meno (478 orang/hari), bukan kapasitas kapal.

## Sumber data

Data sekunder dari BPS Kabupaten Lombok Utara (2026), jurnal penelitian terdahulu tentang Gili Matra,
dan harga operator wisata. Rincian sumber dan label tiap parameter ada di `hasil/data_parameter.csv`
dan di artikel.

## Penggunaan AI

Penyusunan model, kode, dan draf teks dibantu Claude Opus 5.5 (Claude Code). Seluruh hasil
diverifikasi peneliti dengan menjalankan kode di Google Colab dan menghitung ulang solusi dasar secara manual.
