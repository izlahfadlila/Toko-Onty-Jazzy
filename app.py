from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PENJUALAN_PATH = BASE_DIR / "data_penjualan_3bulan.csv"
FORECAST_PATH = BASE_DIR / "hasil_forecast_7hari.csv"
REKOMENDASI_PATH = BASE_DIR / "rekomendasi_stok_mingguan.csv"
STOK_AKTUAL_PATH = BASE_DIR / "stok_aktual.csv"

HARI_INDONESIA = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

SUPPLIER_OPTIONS = [
    "Grosir Lokal (Same-Day)",
    "Shopee (3-4 Hari)",
]


def format_rupiah(value: float | int) -> str:
    """Format numeric value into Indonesian Rupiah string."""
    return f"Rp {int(round(value)):,}".replace(",", ".")


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Generate time-series features consistent with forecast.py."""
    d = data.copy()
    d["DayOfWeek"] = d["Tanggal"].dt.dayofweek
    d["DayOfMonth"] = d["Tanggal"].dt.day
    d["Is_Payday"] = d["DayOfMonth"].apply(
        lambda x: 1 if (1 <= x <= 5 or 25 <= x <= 30) else 0
    )
    d["Is_Rabu"] = (d["DayOfWeek"] == 2).astype(int)
    d["Trend_Index"] = d.groupby("Nama_Produk").cumcount()
    d["Lag_7"] = d.groupby("Nama_Produk")["Qty_Terjual"].shift(7)
    d["Rolling_Mean_7"] = d.groupby("Nama_Produk")["Qty_Terjual"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )
    d["Lag_7"] = d["Lag_7"].fillna(d["Rolling_Mean_7"]).fillna(d["Qty_Terjual"])
    d["Rolling_Mean_7"] = d["Rolling_Mean_7"].fillna(d["Qty_Terjual"])
    return d


def rerun_forecast_pipeline() -> tuple[pd.DataFrame, str]:
    """Re-evaluate candidate models on data_penjualan_3bulan.csv and regenerate 7-day forecast."""
    df = pd.read_csv(DATA_PENJUALAN_PATH)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df = df.sort_values(["Nama_Produk", "Tanggal"]).reset_index(drop=True)

    df_feat = create_features(df)
    cutoff_date = df_feat["Tanggal"].max() - pd.Timedelta(days=13)
    train_df = df_feat[df_feat["Tanggal"] < cutoff_date].copy()
    test_df = df_feat[df_feat["Tanggal"] >= cutoff_date].copy()

    cat_cols = ["Nama_Produk", "DayOfWeek"]
    num_cols = ["Is_Weekend", "Is_Payday", "Is_Rabu", "Trend_Index", "Lag_7", "Rolling_Mean_7"]

    X_train, y_train = train_df[cat_cols + num_cols], train_df["Qty_Terjual"]
    X_test, y_test = test_df[cat_cols + num_cols], test_df["Qty_Terjual"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    models = {
        "Poisson Regression": Pipeline([
            ("prep", preprocessor),
            ("model", PoissonRegressor(alpha=0.1, max_iter=500)),
        ]),
        "Ridge Regression": Pipeline([
            ("prep", preprocessor),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)),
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
                random_state=42,
            )),
        ]),
    }

    eval_results = []
    best_model_name = None
    best_mae = float("inf")

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds_clean = np.maximum(0, pipe.predict(X_test))
        mae = mean_absolute_error(y_test, preds_clean)
        rmse = root_mean_squared_error(y_test, preds_clean)
        eval_results.append({
            "Model": name,
            "MAE (Unit/Hari)": round(mae, 3),
            "RMSE (Unit/Hari)": round(rmse, 3),
        })
        if mae < best_mae:
            best_mae = mae
            best_model_name = name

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
        rolling_7 = float(np.mean(last_7_qty))

        for step, f_date in enumerate(future_dates, start=1):
            dow = f_date.dayofweek
            dom = f_date.day
            lag_val = last_7_qty[step - 1] if step - 1 < len(last_7_qty) else rolling_7
            future_rows.append({
                "Tanggal": f_date.strftime("%Y-%m-%d"),
                "Nama_Produk": p_name,
                "Harga_Satuan": p_harga,
                "DayOfWeek": dow,
                "Is_Weekend": 1 if dow in [5, 6] else 0,
                "Is_Payday": 1 if (1 <= dom <= 5 or 25 <= dom <= 30) else 0,
                "Is_Rabu": 1 if dow == 2 else 0,
                "Trend_Index": last_trend + step,
                "Lag_7": lag_val,
                "Rolling_Mean_7": rolling_7,
            })

    future_df = pd.DataFrame(future_rows)
    raw_forecast = best_pipeline.predict(future_df[cat_cols + num_cols])
    future_df["Prediksi_Harian_Desimal"] = np.maximum(0, raw_forecast).round(2)
    future_df["Rekomendasi_Stok_Harian"] = np.rint(future_df["Prediksi_Harian_Desimal"]).astype(int)

    rekomendasi_mingguan = future_df.groupby(["Nama_Produk", "Harga_Satuan"]).agg(
        Total_Prediksi_7Hari=("Rekomendasi_Stok_Harian", "sum"),
        Rata2_Harian=("Prediksi_Harian_Desimal", "mean"),
    ).reset_index()
    rekomendasi_mingguan["Safety_Stock"] = np.ceil(
        rekomendasi_mingguan["Total_Prediksi_7Hari"] * 0.20
    ).astype(int)
    rekomendasi_mingguan["Target_Belanja_Stok"] = (
        rekomendasi_mingguan["Total_Prediksi_7Hari"] + rekomendasi_mingguan["Safety_Stock"]
    )
    rekomendasi_mingguan["Estimasi_Modal_Belanja"] = (
        rekomendasi_mingguan["Target_Belanja_Stok"] * rekomendasi_mingguan["Harga_Satuan"]
    )

    future_df.to_csv(FORECAST_PATH, index=False)
    rekomendasi_mingguan.to_csv(REKOMENDASI_PATH, index=False)

    eval_df = pd.DataFrame(eval_results).sort_values("MAE (Unit/Hari)").reset_index(drop=True)
    return eval_df, best_model_name


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load historical sales, 7-day forecast, and weekly stock recommendation CSVs."""
    sales = pd.read_csv(DATA_PENJUALAN_PATH)
    sales["Tanggal"] = pd.to_datetime(sales["Tanggal"])

    forecast = pd.read_csv(FORECAST_PATH)
    forecast["Tanggal"] = pd.to_datetime(forecast["Tanggal"])

    rekom = pd.read_csv(REKOMENDASI_PATH)
    return sales, forecast, rekom


def load_or_init_stock(rekom_df: pd.DataFrame) -> pd.DataFrame:
    """Load current physical stock CSV or initialize defaults on first run."""
    if STOK_AKTUAL_PATH.exists():
        stok_df = pd.read_csv(STOK_AKTUAL_PATH)
        merged = rekom_df[["Nama_Produk"]].merge(stok_df, on="Nama_Produk", how="left")
        merged["Stok_Saat_Ini"] = merged["Stok_Saat_Ini"].fillna(0).astype(int)
        merged["Pemasok"] = merged["Pemasok"].fillna(SUPPLIER_OPTIONS[0])
        return merged

    # Nilai awal simulasi agar status Kritis/Perlu Restock/Aman langsung terlihat saat demo
    default_rows = []
    for idx, row in rekom_df.sort_values("Nama_Produk").iterrows():
        safety = int(row["Safety_Stock"])
        target = int(row["Target_Belanja_Stok"])
        if idx % 3 == 0:
            stok_awal = max(0, safety - 2)
            pemasok = SUPPLIER_OPTIONS[1]
        elif idx % 3 == 1:
            stok_awal = safety + max(1, (target - safety) // 2)
            pemasok = SUPPLIER_OPTIONS[0]
        else:
            stok_awal = target + 3
            pemasok = SUPPLIER_OPTIONS[0]

        default_rows.append({
            "Nama_Produk": row["Nama_Produk"],
            "Stok_Saat_Ini": stok_awal,
            "Pemasok": pemasok,
        })

    stok_df = pd.DataFrame(default_rows)
    stok_df.to_csv(STOK_AKTUAL_PATH, index=False)
    return stok_df


def classify_stock_status(stok: int, safety: int, target: int) -> str:
    """Return stock alert badge based on current stock vs safety stock and weekly target."""
    if stok <= safety:
        return "🔴 Kritis (Segera Order)"
    if stok < target:
        return "🟡 Perlu Restock"
    return "🟢 Aman"


def render_demand_tab(sales_df: pd.DataFrame, forecast_df: pd.DataFrame, rekom_df: pd.DataFrame) -> None:
    """Render Tab 1: Demand Pelanggan (Historis, Forecast 7 Hari, & Pola Permintaan)."""
    st.subheader("📈 Pemantauan & Peramalan Demand Pelanggan")
    st.caption(
        "Mendukung proses **SCOR - Plan** untuk menggantikan perkiraan manual dengan peramalan berbasis data historis."
    )

    col_f1, col_f2 = st.columns([2, 1])
    produk_options = ["Semua Produk"] + sorted(sales_df["Nama_Produk"].unique().tolist())
    with col_f1:
        selected_product = st.selectbox("Pilih Produk", produk_options, key="demand_product")
    with col_f2:
        hist_window = st.selectbox(
            "Rentang Data Historis",
            ["14 Hari Terakhir", "30 Hari Terakhir", "Semua (3 Bulan)"],
            index=1,
        )

    if selected_product == "Semua Produk":
        sales_filtered = sales_df.copy()
        forecast_filtered = forecast_df.copy()
        rekom_filtered = rekom_df.copy()
    else:
        sales_filtered = sales_df[sales_df["Nama_Produk"] == selected_product].copy()
        forecast_filtered = forecast_df[forecast_df["Nama_Produk"] == selected_product].copy()
        rekom_filtered = rekom_df[rekom_df["Nama_Produk"] == selected_product].copy()

    # KPI Ringkas
    total_qty_3bln = int(sales_filtered["Qty_Terjual"].sum())
    avg_daily = sales_filtered.groupby("Tanggal")["Qty_Terjual"].sum().mean()
    total_pred_7d = int(rekom_filtered["Total_Prediksi_7Hari"].sum())
    est_omzet_7d = float(
        (forecast_filtered["Rekomendasi_Stok_Harian"] * forecast_filtered["Harga_Satuan"]).sum()
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Terjual (3 Bulan)", f"{total_qty_3bln:,} unit")
    k2.metric("Rata-rata Demand Harian", f"{avg_daily:.1f} unit/hari")
    k3.metric("Prediksi 7 Hari ke Depan", f"{total_pred_7d:,} unit")
    k4.metric("Estimasi Omzet 7 Hari", format_rupiah(est_omzet_7d))

    # Grafik Historis vs Forecast 7 Hari
    hist_daily = (
        sales_filtered.groupby("Tanggal", as_index=False)["Qty_Terjual"]
        .sum()
        .rename(columns={"Qty_Terjual": "Jumlah"})
    )
    hist_daily["Tipe"] = "Aktual (Historis)"

    if hist_window == "14 Hari Terakhir":
        hist_daily = hist_daily.tail(14)
    elif hist_window == "30 Hari Terakhir":
        hist_daily = hist_daily.tail(30)

    fc_daily = (
        forecast_filtered.groupby("Tanggal", as_index=False)["Prediksi_Harian_Desimal"]
        .sum()
        .rename(columns={"Prediksi_Harian_Desimal": "Jumlah"})
    )
    fc_daily["Tipe"] = "Forecast (7 Hari)"

    chart_df = pd.concat([hist_daily, fc_daily], ignore_index=True)

    line_chart = (
        alt.Chart(chart_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Tanggal:T", title="Tanggal"),
            y=alt.Y("Jumlah:Q", title="Jumlah Permintaan (Unit)"),
            color=alt.Color(
                "Tipe:N",
                scale=alt.Scale(
                    domain=["Aktual (Historis)", "Forecast (7 Hari)"],
                    range=["#1f77b4", "#ff7f0e"],
                ),
                legend=alt.Legend(title="Keterangan", orient="top"),
            ),
            strokeDash=alt.condition(
                alt.datum.Tipe == "Forecast (7 Hari)",
                alt.value([5, 4]),
                alt.value([0]),
            ),
            tooltip=[
                alt.Tooltip("Tanggal:T", title="Tanggal", format="%Y-%m-%d"),
                alt.Tooltip("Tipe:N", title="Tipe"),
                alt.Tooltip("Jumlah:Q", title="Unit", format=".2f"),
            ],
        )
        .properties(height=340)
        .interactive()
    )
    st.altair_chart(line_chart, use_container_width=True)

    # Pola Permintaan Pelanggan (Weekend vs Weekday & Payday vs Non-Payday)
    st.markdown("#### 🔍 Pola Permintaan Pelanggan")
    c_left, c_right = st.columns(2)

    with c_left:
        weekend_agg = (
            sales_filtered.groupby(["Tanggal", "Is_Weekend"], as_index=False)["Qty_Terjual"]
            .sum()
            .groupby("Is_Weekend", as_index=False)["Qty_Terjual"]
            .mean()
        )
        weekend_agg["Kategori"] = weekend_agg["Is_Weekend"].map(
            {0: "Hari Kerja (Senin–Jumat)", 1: "Akhir Pekan (Sabtu–Minggu)"}
        )
        bar_wknd = (
            alt.Chart(weekend_agg)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Kategori:N", title=""),
                y=alt.Y("Qty_Terjual:Q", title="Rata-rata Unit/Hari"),
                color=alt.Color("Kategori:N", legend=None),
                tooltip=[
                    alt.Tooltip("Kategori:N", title="Hari"),
                    alt.Tooltip("Qty_Terjual:Q", title="Rata-rata/Hari", format=".2f"),
                ],
            )
            .properties(title="Weekday vs Weekend (Data Historis)", height=250)
        )
        st.altair_chart(bar_wknd, use_container_width=True)

    with c_right:
        payday_agg = (
            forecast_filtered.groupby(["Tanggal", "Is_Payday"], as_index=False)["Prediksi_Harian_Desimal"]
            .sum()
            .groupby("Is_Payday", as_index=False)["Prediksi_Harian_Desimal"]
            .mean()
        )
        payday_agg["Kategori"] = payday_agg["Is_Payday"].map(
            {0: "Non-Payday", 1: "Payday (Tgl 1–5 / 25–30)"}
        )
        bar_pay = (
            alt.Chart(payday_agg)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Kategori:N", title=""),
                y=alt.Y("Prediksi_Harian_Desimal:Q", title="Rata-rata Prediksi/Hari"),
                color=alt.Color("Kategori:N", legend=None),
                tooltip=[
                    alt.Tooltip("Kategori:N", title="Periode"),
                    alt.Tooltip("Prediksi_Harian_Desimal:Q", title="Rata-rata/Hari", format=".2f"),
                ],
            )
            .properties(title="Payday vs Non-Payday (Forecast 7 Hari)", height=250)
        )
        st.altair_chart(bar_pay, use_container_width=True)

    # Tabel Rincian Forecast 7 Hari
    with st.expander("📋 Lihat Tabel Rincian Forecast 7 Hari ke Depan"):
        tampil_fc = forecast_filtered.copy()
        tampil_fc["Tanggal"] = tampil_fc["Tanggal"].dt.strftime("%Y-%m-%d")
        tampil_fc["Hari"] = tampil_fc["DayOfWeek"].map(HARI_INDONESIA)
        st.dataframe(
            tampil_fc[
                [
                    "Tanggal",
                    "Hari",
                    "Nama_Produk",
                    "Prediksi_Harian_Desimal",
                    "Rekomendasi_Stok_Harian",
                    "Is_Weekend",
                    "Is_Payday",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    # Form Input Transaksi Baru
    with st.expander("➕ Catat Penjualan Harian Baru"):
        produk_harga = (
            sales_df[["Nama_Produk", "Harga_Satuan"]]
            .drop_duplicates()
            .set_index("Nama_Produk")["Harga_Satuan"]
            .to_dict()
        )
        with st.form("form_tambah_penjualan"):
            fc1, fc2, fc3 = st.columns(3)
            tgl_baru = fc1.date_input("Tanggal Transaksi", value=sales_df["Tanggal"].max().date())
            prod_baru = fc2.selectbox("Nama Produk", sorted(produk_harga.keys()))
            qty_baru = fc3.number_input("Qty Terjual", min_value=1, value=1, step=1)
            submitted = st.form_submit_button("Simpan Transaksi")

            if submitted:
                harga_satuan = int(produk_harga[prod_baru])
                dow = tgl_baru.weekday()
                new_row = pd.DataFrame([{
                    "Tanggal": tgl_baru.strftime("%Y-%m-%d"),
                    "Hari": HARI_INDONESIA[dow],
                    "Is_Weekend": 1 if dow in [5, 6] else 0,
                    "Nama_Produk": prod_baru,
                    "Harga_Satuan": harga_satuan,
                    "Qty_Terjual": int(qty_baru),
                    "Total_Harga": int(qty_baru) * harga_satuan,
                }])
                raw_sales = pd.read_csv(DATA_PENJUALAN_PATH)
                updated_sales = pd.concat([raw_sales, new_row], ignore_index=True)
                updated_sales.to_csv(DATA_PENJUALAN_PATH, index=False)
                st.cache_data.clear()
                st.success(
                    f"Transaksi {prod_baru} ({qty_baru} unit) tersimpan! Klik 'Hitung Ulang Forecast' di sidebar untuk memperbarui prediksi."
                )
                st.rerun()


def render_stock_tab(rekom_df: pd.DataFrame) -> None:
    """Render Tab 2: Manajemen Stok & Rekomendasi Belanja."""
    st.subheader("📦 Manajemen Stok & Rekomendasi Belanja Pemasok")
    st.caption(
        "Mendukung proses **SCOR - Source & Make**: kartu stok digital + perhitungan otomatis kebutuhan belanja dengan *Safety Stock* 20%."
    )

    stok_df = load_or_init_stock(rekom_df)
    merged = rekom_df.merge(stok_df, on="Nama_Produk", how="left")
    merged["Stok_Saat_Ini"] = merged["Stok_Saat_Ini"].fillna(0).astype(int)
    merged["Pemasok"] = merged["Pemasok"].fillna(SUPPLIER_OPTIONS[0])
    merged["Saran_Beli"] = (merged["Target_Belanja_Stok"] - merged["Stok_Saat_Ini"]).clip(lower=0)
    merged["Modal_Belanja_Aktual"] = merged["Saran_Beli"] * merged["Harga_Satuan"]
    merged["Status"] = merged.apply(
        lambda r: classify_stock_status(
            int(r["Stok_Saat_Ini"]), int(r["Safety_Stock"]), int(r["Target_Belanja_Stok"])
        ),
        axis=1,
    )

    # KPI Cards Stok
    jml_kritis = int((merged["Stok_Saat_Ini"] <= merged["Safety_Stock"]).sum())
    jml_restock = int(
        ((merged["Stok_Saat_Ini"] > merged["Safety_Stock"]) & (merged["Stok_Saat_Ini"] < merged["Target_Belanja_Stok"])).sum()
    )
    total_beli = int(merged["Saran_Beli"].sum())
    total_modal = float(merged["Modal_Belanja_Aktual"].sum())

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("🔴 Status Kritis", f"{jml_kritis} produk")
    s2.metric("🟡 Perlu Restock", f"{jml_restock} produk")
    s3.metric("Total Saran Beli", f"{total_beli:,} unit")
    s4.metric("Estimasi Modal Belanja", format_rupiah(total_modal))

    st.markdown("#### ✏️ Input Stok Fisik Saat Ini & Pemasok")
    st.info(
        "Ubah kolom **Stok_Saat_Ini** atau **Pemasok** sesuai kondisi gudang/rumah saat ini, lalu klik **Simpan Perubahan Stok**."
    )

    editor_df = merged[
        [
            "Nama_Produk",
            "Stok_Saat_Ini",
            "Pemasok",
            "Total_Prediksi_7Hari",
            "Safety_Stock",
            "Target_Belanja_Stok",
            "Saran_Beli",
            "Modal_Belanja_Aktual",
            "Status",
        ]
    ].sort_values(["Saran_Beli", "Total_Prediksi_7Hari"], ascending=[False, False])

    edited = st.data_editor(
        editor_df,
        use_container_width=True,
        hide_index=True,
        disabled=[
            "Nama_Produk",
            "Total_Prediksi_7Hari",
            "Safety_Stock",
            "Target_Belanja_Stok",
            "Saran_Beli",
            "Modal_Belanja_Aktual",
            "Status",
        ],
        column_config={
            "Nama_Produk": st.column_config.TextColumn("Produk"),
            "Stok_Saat_Ini": st.column_config.NumberColumn("Stok Saat Ini", min_value=0, step=1),
            "Pemasok": st.column_config.SelectboxColumn("Pemasok", options=SUPPLIER_OPTIONS),
            "Total_Prediksi_7Hari": st.column_config.NumberColumn("Prediksi 7 Hari"),
            "Safety_Stock": st.column_config.NumberColumn("Safety Stock (20%)"),
            "Target_Belanja_Stok": st.column_config.NumberColumn("Target Stok"),
            "Saran_Beli": st.column_config.NumberColumn("Saran Beli (Unit)"),
            "Modal_Belanja_Aktual": st.column_config.NumberColumn("Estimasi Modal (Rp)", format="Rp %d"),
            "Status": st.column_config.TextColumn("Status Stok"),
        },
        key="stock_editor",
    )

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        if st.button("💾 Simpan Perubahan Stok", type="primary"):
            to_save = edited[["Nama_Produk", "Stok_Saat_Ini", "Pemasok"]].copy()
            to_save.to_csv(STOK_AKTUAL_PATH, index=False)
            st.success("Stok aktual berhasil disimpan!")
            st.rerun()

    with col_btn2:
        daftar_belanja = edited[edited["Saran_Beli"] > 0][
            ["Nama_Produk", "Pemasok", "Stok_Saat_Ini", "Target_Belanja_Stok", "Saran_Beli", "Modal_Belanja_Aktual", "Status"]
        ]
        st.download_button(
            "⬇️ Download Daftar Belanja (CSV)",
            data=daftar_belanja.to_csv(index=False).encode("utf-8"),
            file_name="daftar_belanja_mingguan.csv",
            mime="text/csv",
        )

    # Visualisasi Perbandingan Stok Saat Ini vs Target Stok
    st.markdown("#### 📊 Perbandingan Stok Saat Ini vs Target Stok Mingguan")
    chart_stock = edited.melt(
        id_vars=["Nama_Produk"],
        value_vars=["Stok_Saat_Ini", "Target_Belanja_Stok"],
        var_name="Kategori",
        value_name="Unit",
    )
    chart_stock["Kategori"] = chart_stock["Kategori"].map({
        "Stok_Saat_Ini": "Stok Saat Ini",
        "Target_Belanja_Stok": "Target Stok (Prediksi + Safety Stock)",
    })

    bar_stock = (
        alt.Chart(chart_stock)
        .mark_bar()
        .encode(
            x=alt.X("Nama_Produk:N", title="Produk", sort="-y"),
            y=alt.Y("Unit:Q", title="Jumlah (Unit)"),
            xOffset="Kategori:N",
            color=alt.Color(
                "Kategori:N",
                scale=alt.Scale(range=["#2ca02c", "#1f77b4"]),
                legend=alt.Legend(orient="top", title=""),
            ),
            tooltip=["Nama_Produk:N", "Kategori:N", "Unit:Q"],
        )
        .properties(height=320)
    )
    st.altair_chart(bar_stock, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="Sistem Demand & Stok - Dagangan Serba Murah",
        page_icon="📦",
        layout="wide",
    )

    st.title("📦 Sistem Manajemen Demand & Stok")
    st.markdown("**UMKM Dagangan Serba Murah** — *Dashboard Peramalan Permintaan & Pengelolaan Persediaan*")

    with st.sidebar:
        st.header("⚙️ Panel Kontrol")
        st.markdown(
            "**Profil UMKM:**\n"
            "- Penjualan: Online (IG & WhatsApp)\n"
            "- Pemasok: Grosir Lokal (*Same-Day*) & Shopee (*3–4 Hari*)"
        )
        st.divider()
        if st.button("🔄 Hitung Ulang Forecast (ML)", use_container_width=True):
            with st.spinner("Melatih ulang 4 model & memilih error terkecil..."):
                eval_df, best_name = rerun_forecast_pipeline()
                st.cache_data.clear()
                st.session_state["last_eval"] = eval_df
                st.session_state["best_model"] = best_name
            st.success(f"Selesai! Model terbaik: **{best_name}**")

        if "last_eval" in st.session_state:
            st.caption(f"Evaluasi Model (14 Hari Uji) — Terbaik: **{st.session_state['best_model']}**")
            st.dataframe(st.session_state["last_eval"], use_container_width=True, hide_index=True)

    sales_df, forecast_df, rekom_df = load_data()

    tab_demand, tab_stock = st.tabs([
        "📈 Demand Pelanggan (Forecast)",
        "📋 Manajemen Stok & Restock",
    ])

    with tab_demand:
        render_demand_tab(sales_df, forecast_df, rekom_df)

    with tab_stock:
        render_stock_tab(rekom_df)


if __name__ == "__main__":
    main()
