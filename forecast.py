import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, PoissonRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# 1. Load dataset dummy 3 bulan
df = pd.read_csv("dummy_penjualan_3bulan.csv")
df["Tanggal"] = pd.to_datetime(df["Tanggal"])
df = df.sort_values(["Nama_Produk", "Tanggal"]).reset_index(drop=True)

# 2. Rekayasa Fitur (Feature Engineering) agar error minimal
def create_features(data):
    d = data.copy()
    d["DayOfWeek"] = d["Tanggal"].dt.dayofweek
    d["DayOfMonth"] = d["Tanggal"].dt.day
    d["Is_Payday"] = d["DayOfMonth"].apply(lambda x: 1 if (1 <= x <= 5 or 25 <= x <= 30) else 0)
    d["Is_Rabu"] = (d["DayOfWeek"] == 2).astype(int)
    
    # Indeks tren harian per produk (0 s.d. N)
    d["Trend_Index"] = d.groupby("Nama_Produk").cumcount()
    
    # Fitur historis (Lag 7 hari & Rolling Mean 7 hari sebelumnya agar bebas data leakage)
    d["Lag_7"] = d.groupby("Nama_Produk")["Qty_Terjual"].shift(7)
    d["Rolling_Mean_7"] = d.groupby("Nama_Produk")["Qty_Terjual"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )
    
    # Isi nilai kosong di 7 hari pertama dengan rata-rata rolling awal
    d["Lag_7"] = d["Lag_7"].fillna(d["Rolling_Mean_7"]).fillna(d["Qty_Terjual"])
    d["Rolling_Mean_7"] = d["Rolling_Mean_7"].fillna(d["Qty_Terjual"])
    return d

df_feat = create_features(df)

# 3. Time-Series Train-Test Split (14 hari terakhir sebagai data uji)
cutoff_date = df_feat["Tanggal"].max() - pd.Timedelta(days=13)
train_df = df_feat[df_feat["Tanggal"] < cutoff_date].copy()
test_df = df_feat[df_feat["Tanggal"] >= cutoff_date].copy()

cat_cols = ["Nama_Produk", "DayOfWeek"]
num_cols = ["Is_Weekend", "Is_Payday", "Is_Rabu", "Trend_Index", "Lag_7", "Rolling_Mean_7"]

X_train, y_train = train_df[cat_cols + num_cols], train_df["Qty_Terjual"]
X_test, y_test = test_df[cat_cols + num_cols], test_df["Qty_Terjual"]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols)
    ]
)

# 4. Definisi 4 Kandidat Model (Termasuk XGBoost dengan objective count:poisson)
models = {
    "Poisson Regression": Pipeline([
        ("prep", preprocessor),
        ("model", PoissonRegressor(alpha=0.1, max_iter=500))
    ]),
    "Ridge Regression": Pipeline([
        ("prep", preprocessor),
        ("model", Ridge(alpha=1.0))
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42))
    ]),
    "XGBoost": Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="count:poisson",
            random_state=42
        ))
    ])
}

# 5. Evaluasi Perbandingan Model (MAE & RMSE)
print("=== HASIL EVALUASI 4 MODEL (14 HARI DATA UJI) ===")
eval_results = []
best_model_name = None
best_mae = float("inf")

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    # Clip >= 0 karena jumlah penjualan tidak mungkin negatif
    preds_clean = np.maximum(0, preds)
    
    mae = mean_absolute_error(y_test, preds_clean)
    rmse = root_mean_squared_error(y_test, preds_clean)
    
    eval_results.append({
        "Model": name, 
        "MAE (Unit/Hari)": round(mae, 3), 
        "RMSE (Unit/Hari)": round(rmse, 3)
    })
    
    if mae < best_mae:
        best_mae = mae
        best_model_name = name

eval_df = pd.DataFrame(eval_results).sort_values("MAE (Unit/Hari)")
print(eval_df.to_string(index=False))
print(f"\n-> Model Terbaik (Error Terkecil): {best_model_name}")

# 6. Latih Ulang Model Terbaik pada Seluruh Data (91 Hari) untuk Forecast 7 Hari ke Depan
best_pipeline = models[best_model_name]
best_pipeline.fit(df_feat[cat_cols + num_cols], df_feat["Qty_Terjual"])

last_date = df_feat["Tanggal"].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7, freq="D")
produk_list = df_feat[["Nama_Produk", "Harga_Satuan"]].drop_duplicates()

future_rows = []
for _, prod_row in produk_list.iterrows():
    p_name = prod_row["Nama_Produk"]
    p_harga = prod_row["Harga_Satuan"]
    hist_p = df_feat[df_feat["Nama_Produk"] == p_name].sort_values("Tanggal")
    
    last_trend = hist_p["Trend_Index"].max()
    last_7_qty = hist_p["Qty_Terjual"].tail(7).tolist()
    rolling_7 = np.mean(last_7_qty)
    
    for step, f_date in enumerate(future_dates, start=1):
        dow = f_date.dayofweek
        dom = f_date.day
        future_rows.append({
            "Tanggal": f_date.strftime("%Y-%m-%d"),
            "Nama_Produk": p_name,
            "Harga_Satuan": p_harga,
            "DayOfWeek": dow,
            "Is_Weekend": 1 if dow in [5, 6] else 0,
            "Is_Payday": 1 if (1 <= dom <= 5 or 25 <= dom <= 30) else 0,
            "Is_Rabu": 1 if dow == 2 else 0,
            "Trend_Index": last_trend + step,
            "Lag_7": last_7_qty[step - 1],
            "Rolling_Mean_7": rolling_7
        })

future_df = pd.DataFrame(future_rows)
raw_forecast = best_pipeline.predict(future_df[cat_cols + num_cols])

future_df["Prediksi_Harian_Desimal"] = np.maximum(0, raw_forecast).round(2)
future_df["Rekomendasi_Stok_Harian"] = np.rint(future_df["Prediksi_Harian_Desimal"]).astype(int)

# 7. Ringkasan Rekomendasi Stok 7 Hari ke Depan per Produk
rekomendasi_mingguan = future_df.groupby(["Nama_Produk", "Harga_Satuan"]).agg(
    Total_Prediksi_7Hari=("Rekomendasi_Stok_Harian", "sum"),
    Rata2_Harian=("Prediksi_Harian_Desimal", "mean")
).reset_index()

rekomendasi_mingguan["Safety_Stock"] = np.ceil(rekomendasi_mingguan["Total_Prediksi_7Hari"] * 0.20).astype(int)
rekomendasi_mingguan["Target_Belanja_Stok"] = rekomendasi_mingguan["Total_Prediksi_7Hari"] + rekomendasi_mingguan["Safety_Stock"]
rekomendasi_mingguan["Estimasi_Modal_Belanja"] = rekomendasi_mingguan["Target_Belanja_Stok"] * rekomendasi_mingguan["Harga_Satuan"]

print("\n=== REKOMENDASI KEBUTUHAN STOK 7 HARI KE DEPAN ===")
print(rekomendasi_mingguan.sort_values("Total_Prediksi_7Hari", ascending=False).to_string(index=False))

future_df.to_csv("hasil_forecast_7hari.csv", index=False)
rekomendasi_mingguan.to_csv("rekomendasi_stok_mingguan.csv", index=False)