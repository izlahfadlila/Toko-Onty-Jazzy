import numpy as np
import pandas as pd

# Set seed agar hasil generate konsisten/reproducible setiap kali dijalankan
np.random.seed(42)

# 1. Konfigurasi Rentang Tanggal (3 Bulan: Sept - Nov 2026 = 91 hari)
start_date = "2026-09-01"
end_date = "2026-11-30"
dates = pd.date_range(start=start_date, end=end_date, freq="D")

# Mapping nama hari ke Bahasa Indonesia
hari_map = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu"
}

# 2. Konfigurasi 13 Produk beserta Harga, Tier, dan Base Demand (rata-rata hari biasa)
produk_config = [
    # Tier A: Fast-Moving (kebutuhan harian, base demand tinggi)
    {"nama": "Tisu",         "harga": 20000,  "tier": "A", "base": 5.5, "kategori": "Harian"},
    {"nama": "Kran",         "harga": 8500,   "tier": "A", "base": 4.5, "kategori": "Rumah"},
    {"nama": "Anti Slip",    "harga": 10500,  "tier": "A", "base": 4.0, "kategori": "Rumah"},
    {"nama": "Cetakan",      "harga": 12000,  "tier": "A", "base": 4.2, "kategori": "Dapur"},
    
    # Tier B: Medium-Moving (makanan & alat dapur)
    {"nama": "Sirup",        "harga": 24900,  "tier": "B", "base": 2.8, "kategori": "Makanan"},
    {"nama": "Biskuit",      "harga": 44000,  "tier": "B", "base": 2.5, "kategori": "Makanan"},
    {"nama": "Loyang",       "harga": 37000,  "tier": "B", "base": 2.0, "kategori": "Dapur"},
    {"nama": "Tempat Makan", "harga": 53000,  "tier": "B", "base": 1.8, "kategori": "Dapur"},
    {"nama": "Bantal",       "harga": 22500,  "tier": "B", "base": 2.2, "kategori": "Rumah"},
    
    # Tier C: Slow-Moving (fashion & harga lebih tinggi)
    {"nama": "Coklat",       "harga": 60000,  "tier": "C", "base": 1.2, "kategori": "Makanan"},
    {"nama": "Pakaian",      "harga": 76000,  "tier": "C", "base": 0.9, "kategori": "Fashion"},
    {"nama": "Kaos",         "harga": 93000,  "tier": "C", "base": 0.8, "kategori": "Fashion"},
    {"nama": "Tas",          "harga": 135000, "tier": "C", "base": 0.6, "kategori": "Fashion"},
]

records = []
total_days = len(dates)

for day_idx, current_date in enumerate(dates):
    dow = current_date.dayofweek  # 0=Senin, ..., 6=Minggu
    nama_hari = hari_map[dow]
    is_weekend = 1 if dow in [5, 6] else 0
    day_of_month = current_date.day
    
    # Tren pertumbuhan linear ringan (+15% selama 3 bulan)
    trend_factor = 1.0 + (0.15 * (day_idx / total_days))
    
    for prod in produk_config:
        expected_demand = prod["base"] * trend_factor
        
        # A. Efek Akhir Pekan (Weekly Seasonality)
        if dow == 4:  # Jumat (mulai naik ringan)
            expected_demand *= 1.25 if prod["kategori"] == "Makanan" else 1.15
        elif dow == 5:  # Sabtu
            expected_demand *= 1.65
        elif dow == 6:  # Minggu
            expected_demand *= 1.75
            
        # B. Efek Tanggal Muda / Gajian (Tgl 1-5 & 25-30) khusus Tier C & Makanan
        if (1 <= day_of_month <= 5) or (25 <= day_of_month <= 30):
            if prod["tier"] == "C":
                expected_demand += 1.4
            elif prod["tier"] == "B":
                expected_demand += 0.6
                
        # C. Efek Re-post Katalog Alat Dapur setiap hari Rabu (dow == 2)
        if dow == 2 and prod["kategori"] == "Dapur":
            expected_demand += 1.8
            
        # D. Simulasi Noise Terkontrol (Distribusi Poisson menjaga angka bulat >= 0)
        qty_terjual = int(np.random.poisson(lam=max(0.1, expected_demand)))
        
        total_harga = qty_terjual * prod["harga"]
        
        records.append({
            "Tanggal": current_date.strftime("%Y-%m-%d"),
            "Hari": nama_hari,
            "Is_Weekend": is_weekend,
            "Nama_Produk": prod["nama"],
            "Harga_Satuan": prod["harga"],
            "Qty_Terjual": qty_terjual,
            "Total_Harga": total_harga
        })

# 3. Simpan ke DataFrame & Export ke CSV
df = pd.DataFrame(records)
output_filename = "dummy_penjualan_3bulan.csv"
df.to_csv(output_filename, index=False)

# 4. Ringkasan Pengecekan Pola Data
print(f"Dataset berhasil dibuat: {output_filename}")
print(f"Total baris: {len(df)} ({total_days} hari x {len(produk_config)} produk)\n")

print("=== Rata-rata Qty Terjual: Hari Kerja vs Weekend ===")
print(df.groupby(["Nama_Produk", "Is_Weekend"])["Qty_Terjual"].mean().unstack().round(2))

print("\n=== Total Omzet & Unit Terjual per Produk (3 Bulan) ===")
summary = df.groupby("Nama_Produk").agg(
    Total_Unit=("Qty_Terjual", "sum"),
    Total_Omzet=("Total_Harga", "sum")
).sort_values(by="Total_Omzet", ascending=False)
print(summary)