
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({"font.size": 10, "figure.dpi": 110})
sns.set_style("whitegrid")

SEP = "=" * 70


print(SEP)
print("1. DOC & KHAM PHA DU LIEU")
print(SEP)

df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")
print(f"So dong: {df.shape[0]:,}  |  So cot: {df.shape[1]}")

# Cac cot thieu du lieu
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(f"\nCot thieu du lieu:\n{missing}")


print(f"\n{SEP}")
print("2. TIEN XU LY DU LIEU")
print(SEP)

# Chuyen kieu ngay thang
df["order date (DateOrders)"] = pd.to_datetime(
    df["order date (DateOrders)"], format="%m/%d/%Y %H:%M", errors="coerce")
df["shipping date (DateOrders)"] = pd.to_datetime(
    df["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M", errors="coerce")

# Dac trung thoi gian
df["Order_Year"]      = df["order date (DateOrders)"].dt.year
df["Order_Month"]     = df["order date (DateOrders)"].dt.month
df["Order_Quarter"]   = df["order date (DateOrders)"].dt.quarter
df["Order_DayOfWeek"] = df["order date (DateOrders)"].dt.dayofweek

season_map = {12:"Winter",1:"Winter",2:"Winter",
              3:"Spring",4:"Spring",5:"Spring",
              6:"Summer",7:"Summer",8:"Summer",
              9:"Autumn",10:"Autumn",11:"Autumn"}
df["Season"] = df["Order_Month"].map(season_map)

# Chenh lech ngay giao hang
df["Shipping_Delay"] = df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]

# Cac cot loai bo cho mo hinh
PRIVACY_COLS = ["Customer Email","Customer Password","Customer Fname","Customer Lname",
                "Customer Street","Customer Zipcode","Order Zipcode",
                "Product Description","Product Image",
                "order date (DateOrders)","shipping date (DateOrders)",
                "Order Id","Order Item Id","Order Customer Id",
                "Order Item Cardprod Id","Product Card Id","Product Category Id",
                "Customer Id","Department Id","Category Id"]


print(f"\n{SEP}")
print("3. MO HINH RF-1 – PHAN LOAI RUI RO GIAO HANG TRE")
print(SEP)

LEAKY_CLF = ["Days for shipping (real)", "Shipping_Delay", "Delivery Status",
             "Benefit per order","Order Profit Per Order","Sales per customer",
             "Order Item Profit Ratio"]

df_clf = df.drop(columns=PRIVACY_COLS + LEAKY_CLF, errors="ignore")
cat_cols = df_clf.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    df_clf[col] = LabelEncoder().fit_transform(df_clf[col].astype(str))
df_clf.dropna(inplace=True)

TARGET_CLF = "Late_delivery_risk"
X_clf = df_clf.drop(columns=[TARGET_CLF])
y_clf = df_clf[TARGET_CLF]

X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

rf_clf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=5,
                                class_weight="balanced", random_state=42, n_jobs=-1)
rf_clf.fit(X_tr_c, y_tr_c)
y_pred_c = rf_clf.predict(X_te_c)
acc_clf = (y_pred_c == y_te_c).mean() * 100

print("\nBao cao phan loai (Rui ro giao hang tre):")
print(classification_report(y_te_c, y_pred_c, target_names=["Dung han","Tre"]))

fi_clf = pd.Series(rf_clf.feature_importances_, index=X_clf.columns).sort_values(ascending=False)
print(f"Top 10 yeu to anh huong den giao hang tre:\n{fi_clf.head(10).to_string()}")


print(f"\n{SEP}")
print("4. MO HINH RF-2 – DU DOAN LOI NHUAN DON HANG")
print(SEP)

LEAKY_REG = ["Benefit per order","Sales per customer","Order Item Profit Ratio",
             "Delivery Status","Days for shipping (real)","Shipping_Delay",
             "Late_delivery_risk"]

df_reg = df.drop(columns=PRIVACY_COLS + LEAKY_REG, errors="ignore")
cat_cols_r = df_reg.select_dtypes(include="object").columns.tolist()
for col in cat_cols_r:
    df_reg[col] = LabelEncoder().fit_transform(df_reg[col].astype(str))
df_reg.dropna(inplace=True)

TARGET_REG = "Order Profit Per Order"
X_reg = df_reg.drop(columns=[TARGET_REG])
y_reg = df_reg[TARGET_REG]

X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42)

rf_reg = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=5,
                               random_state=42, n_jobs=-1)
rf_reg.fit(X_tr_r, y_tr_r)
y_pred_r = rf_reg.predict(X_te_r)

mae  = mean_absolute_error(y_te_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_te_r, y_pred_r))
r2   = r2_score(y_te_r, y_pred_r)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

fi_reg = pd.Series(rf_reg.feature_importances_, index=X_reg.columns).sort_values(ascending=False)
print(f"\nTop 10 yeu to anh huong loi nhuan:\n{fi_reg.head(10).to_string()}")

print(f"\n{SEP}")
print("5. TRICH XUAT INSIGHT & VISUALIZATION (5.1 - 5.8)")
print(SEP)

SEASON_ORDER = ["Spring","Summer","Autumn","Winter"]

fig, axes = plt.subplots(4, 2, figsize=(18, 22))
fig.suptitle(
    "PHAN TICH CHUOI CUNG UNG – DataCo Supply Chain\n"
    "Xu huong don hang · Mua vu · Khu vuc · Danh muc · Van chuyen · Rui ro giao hang",
    fontsize=14, fontweight="bold", y=1.002)

axes = axes.flatten()   # danh so 0..7 tuong ung bieu do 5.1..5.8

# ── 5.1 Xu huong so don theo nam & thang ──────────────────────────────────
ax = axes[0]
monthly = df.groupby(["Order_Year","Order_Month"]).size().reset_index(name="Count")
for yr, grp in monthly.groupby("Order_Year"):
    ax.plot(grp["Order_Month"], grp["Count"], marker="o", label=str(yr), lw=2)
ax.set_title("Bieu do 5.1 – Don hang theo Thang & Nam", fontweight="bold", fontsize=11)
ax.set_xlabel("Thang"); ax.set_ylabel("So don hang")
ax.legend(title="Nam", fontsize=9)
ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
ax.grid(axis="y", alpha=0.4)

# ── 5.2 Phan phoi don hang theo Mua ───────────────────────────────────────
ax = axes[1]
sc = df["Season"].value_counts().reindex(SEASON_ORDER)
colors_sea = ["#4CAF50","#FF9800","#F44336","#2196F3"]
bars = ax.bar(sc.index, sc.values, color=colors_sea, edgecolor="white", width=0.55)
ax.set_title("Bieu do 5.2 – Don hang theo Mua", fontweight="bold", fontsize=11)
ax.set_ylabel("So don hang")
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+180,
            f"{b.get_height():,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.grid(axis="y", alpha=0.4)

# ── 5.3 Top 12 khu vuc dat hang ───────────────────────────────────────────
ax = axes[2]
rc = df["Order Region"].value_counts().head(12)
colors3 = sns.color_palette("tab10", 12)
bars3 = ax.barh(rc.index[::-1], rc.values[::-1], color=colors3, edgecolor="white")
ax.set_title("Bieu do 5.3 – Top 12 Khu vuc dat hang", fontweight="bold", fontsize=11)
ax.set_xlabel("So don hang")
for b in bars3:
    ax.text(b.get_width()+100, b.get_y()+b.get_height()/2,
            f"{int(b.get_width()):,}", va="center", fontsize=8)
ax.grid(axis="x", alpha=0.4)

# ── 5.4 Doanh thu theo Danh muc (Top 12) ──────────────────────────────────
ax = axes[3]
cat_s = df.groupby("Category Name")["Sales"].sum().sort_values(ascending=False).head(12)
bars4 = ax.barh(cat_s.index[::-1], cat_s.values[::-1],
                color=sns.color_palette("Blues_r", 12), edgecolor="white")
ax.set_title("Bieu do 5.4 – Doanh thu theo Danh muc (Top 12)", fontweight="bold", fontsize=11)
ax.set_xlabel("Tong doanh thu ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1e6:.1f}M"))
ax.grid(axis="x", alpha=0.4)

# ── 5.5 Loi nhuan TB theo Danh muc ─────────────────────────────────────────
ax = axes[4]
cat_p = df.groupby("Category Name")["Order Profit Per Order"].mean().sort_values(ascending=False).head(12)
colors5 = ["#d73027" if v < 0 else "#4575b4" for v in cat_p.values[::-1]]
ax.barh(cat_p.index[::-1], cat_p.values[::-1], color=colors5, edgecolor="white")
ax.axvline(0, color="black", lw=1.2, ls="--")
ax.set_title("Bieu do 5.5 – Loi nhuan TB theo Danh muc", fontweight="bold", fontsize=11)
ax.set_xlabel("Loi nhuan trung binh ($)")
ax.grid(axis="x", alpha=0.3)

ax = axes[5]
ax.hist(df["Days for shipping (real)"].dropna(), bins=10, alpha=0.75,
        label="Thuc te", color="#2196F3", edgecolor="white")
ax.hist(df["Days for shipment (scheduled)"].dropna(), bins=10, alpha=0.75,
        label="Lich hen", color="#FF9800", edgecolor="white")
ax.set_title("Bieu do 5.6 – Thoi gian van chuyen: Thuc te vs Lich hen",
             fontweight="bold", fontsize=11)
ax.set_xlabel("So ngay"); ax.set_ylabel("Tan suat")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.4)

ax = axes[6]
late_mode = df.groupby("Shipping Mode")["Late_delivery_risk"].mean().sort_values(ascending=False)
bars7 = ax.bar(late_mode.index, late_mode.values*100,
               color=sns.color_palette("Reds_r", len(late_mode)), edgecolor="white", width=0.5)
ax.set_title("Bieu do 5.7 – % Giao hang tre theo Phuong thuc van chuyen",
             fontweight="bold", fontsize=11)
ax.set_ylabel("Ti le giao tre (%)"); ax.set_ylim(0, 105)
for b in bars7:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.2,
            f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.grid(axis="y", alpha=0.4)

# ── 5.8 Ti le giao hang tre theo Khu vuc (Top 10) ──────────────────────────
ax = axes[7]
late_reg = (df.groupby("Order Region")["Late_delivery_risk"]
            .mean().sort_values(ascending=False).head(10))
bars8 = ax.barh(late_reg.index[::-1], late_reg.values[::-1]*100,
                color=sns.color_palette("OrRd_r", 10), edgecolor="white")
ax.set_title("Bieu do 5.8 – % Giao tre theo Khu vuc (Top 10)",
             fontweight="bold", fontsize=11)
ax.set_xlabel("Ti le giao tre (%)")
for b in bars8:
    ax.text(b.get_width()+0.4, b.get_y()+b.get_height()/2,
            f"{b.get_width():.1f}%", va="center", fontsize=8)
ax.grid(axis="x", alpha=0.4)

plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig("supply_chain_insights.png", bbox_inches="tight", dpi=120)
plt.close()
print("Bieu do da luu: supply_chain_insights.png")


print(f"\n{SEP}")
print("6. TONG HOP INSIGHT CHINH")
print(SEP)

late_pct       = float(df["Late_delivery_risk"].mean() * 100)
avg_profit     = float(df["Order Profit Per Order"].mean())
total_revenue  = float(df["Sales"].sum())
total_profit   = float(df["Order Profit Per Order"].sum())
top_mode_late  = df.groupby("Shipping Mode")["Late_delivery_risk"].mean().idxmax()
top_region_ord = df["Order Region"].value_counts().idxmax()
top_season     = df["Season"].value_counts().idxmax()
top_cat_pft    = df.groupby("Category Name")["Order Profit Per Order"].mean().idxmax()
top_market_pft = df.groupby("Market")["Order Profit Per Order"].mean().idxmax()
top_seg_ord    = df["Customer Segment"].value_counts().idxmax()
top_seg_rev    = df.groupby("Customer Segment")["Sales"].sum().idxmax()
top_fi_late    = fi_clf.index[0]
top_fi_profit  = fi_reg.index[0]
top_late_region = df.groupby("Order Region")["Late_delivery_risk"].mean().idxmax()

print(f"""
[A] XU HUONG DON HANG & VAN CHUYEN
    - Tong don hang      : {len(df):,}
    - Ti le giao TRE     : {late_pct:.1f}%
    - Phuong thuc tre nhieu nhat : {top_mode_late}
    - Khu vuc don hang nhieu nhat: {top_region_ord}
    - Mua dat hang nhieu nhat    : {top_season}

[B] LOI NHUAN & DOANH THU
    - Tong doanh thu     : ${total_revenue:,.0f}
    - Tong loi nhuan     : ${total_profit:,.0f}
    - Loi nhuan TB/don   : ${avg_profit:.2f}
    - Danh muc loi nhuan cao nhat: {top_cat_pft}
    - Market loi nhuan cao nhat  : {top_market_pft}

[C] PHAN KHUC KHACH HANG
    - Phan khuc nhieu don nhat   : {top_seg_ord}
    - Phan khuc doanh thu cao nhat: {top_seg_rev}

[D] KET QUA MO HINH RANDOM FOREST
    - RF phan loai rui ro tre   : Accuracy = {acc_clf:.1f}%
    - RF du doan loi nhuan      : R2 = {r2:.3f}, MAE = ${mae:.1f}
    - Yeu to quan trong nhat (tre)     : {top_fi_late}
    - Yeu to quan trong nhat (loi nhuan): {top_fi_profit}

[E] GOI Y KE HOACH NHAN LUC & CUNG UNG
    - Tang cuong nguon luc mua cao diem : {top_season}
    - Cai thien phuong thuc van chuyen  : {top_mode_late}
    - Giam rui ro tre tai khu vuc       : {top_late_region}
""")
print("HOAN THANH PHAN TICH.")


print(f"\n{SEP}")
print("7. XUAT DU LIEU RA CSV")
print(SEP)

# --- 7.1 Insight tong hop (1 dong) ---
summary = pd.DataFrame([{
    "Tong_don_hang": len(df),
    "Ti_le_giao_tre_pct": round(late_pct, 2),
    "Tong_doanh_thu_USD": round(total_revenue, 2),
    "Tong_loi_nhuan_USD": round(total_profit, 2),
    "Loi_nhuan_TB_don_USD": round(avg_profit, 2),
    "Mua_nhieu_don_nhat": top_season,
    "Khu_vuc_nhieu_don_nhat": top_region_ord,
    "Khu_vuc_tre_nhieu_nhat": top_late_region,
    "Phuong_thuc_tre_nhat": top_mode_late,
    "Danh_muc_loi_nhuan_cao": top_cat_pft,
    "Market_loi_nhuan_cao": top_market_pft,
    "Phan_khuc_nhieu_don": top_seg_ord,
    "RF1_Accuracy_pct": round(acc_clf, 2),
    "RF2_MAE": round(mae, 2),
    "RF2_RMSE": round(rmse, 2),
    "RF2_R2": round(r2, 4),
    "RF1_feature_quan_trong_nhat": top_fi_late,
    "RF2_feature_quan_trong_nhat": top_fi_profit,
}])
summary.to_csv("output_summary_insight.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_summary_insight.csv")

# --- 7.2 Don hang theo thang & nam ---
monthly_out = df.groupby(["Order_Year","Order_Month"]).agg(
    So_don=("Order Profit Per Order","count"),
    Tong_doanh_thu=("Sales","sum"),
    Tong_loi_nhuan=("Order Profit Per Order","sum"),
    Ti_le_giao_tre=("Late_delivery_risk","mean"),
).reset_index()
monthly_out["Ti_le_giao_tre_pct"] = (monthly_out["Ti_le_giao_tre"]*100).round(2)
monthly_out.drop(columns="Ti_le_giao_tre", inplace=True)
monthly_out.to_csv("output_don_hang_theo_thang.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_don_hang_theo_thang.csv")

# --- 7.3 Theo Khu vuc ---
region_out = df.groupby("Order Region").agg(
    So_don=("Sales","count"),
    Tong_doanh_thu=("Sales","sum"),
    Loi_nhuan_TB=("Order Profit Per Order","mean"),
    Ti_le_giao_tre_pct=("Late_delivery_risk","mean"),
).reset_index()
region_out["Ti_le_giao_tre_pct"] = (region_out["Ti_le_giao_tre_pct"]*100).round(2)
region_out.sort_values("So_don", ascending=False, inplace=True)
region_out.to_csv("output_theo_khu_vuc.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_theo_khu_vuc.csv")

# --- 7.4 Theo Danh muc san pham ---
cat_out = df.groupby("Category Name").agg(
    So_don=("Sales","count"),
    Tong_doanh_thu=("Sales","sum"),
    Loi_nhuan_TB=("Order Profit Per Order","mean"),
    So_luong_ban=("Order Item Quantity","sum"),
).reset_index()
cat_out.sort_values("Tong_doanh_thu", ascending=False, inplace=True)
cat_out.to_csv("output_theo_danh_muc.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_theo_danh_muc.csv")

# --- 7.5 Theo Phuong thuc van chuyen ---
ship_out = df.groupby("Shipping Mode").agg(
    So_don=("Sales","count"),
    Ti_le_giao_tre_pct=("Late_delivery_risk","mean"),
    Thoi_gian_giao_TB_ngay=("Days for shipping (real)","mean"),
    Thoi_gian_lich_TB_ngay=("Days for shipment (scheduled)","mean"),
    Loi_nhuan_TB=("Order Profit Per Order","mean"),
).reset_index()
ship_out["Ti_le_giao_tre_pct"] = (ship_out["Ti_le_giao_tre_pct"]*100).round(2)
ship_out["Thoi_gian_giao_TB_ngay"] = ship_out["Thoi_gian_giao_TB_ngay"].round(2)
ship_out["Thoi_gian_lich_TB_ngay"] = ship_out["Thoi_gian_lich_TB_ngay"].round(2)
ship_out.sort_values("Ti_le_giao_tre_pct", ascending=False, inplace=True)
ship_out.to_csv("output_theo_phuong_thuc_van_chuyen.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_theo_phuong_thuc_van_chuyen.csv")

# --- 7.6 Feature Importance RF-1 (phan loai tre) ---
fi_clf_out = fi_clf.reset_index()
fi_clf_out.columns = ["Feature", "Importance"]
fi_clf_out.to_csv("output_feature_importance_rui_ro_tre.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_feature_importance_rui_ro_tre.csv")

# --- 7.7 Feature Importance RF-2 (loi nhuan) ---
fi_reg_out = fi_reg.reset_index()
fi_reg_out.columns = ["Feature", "Importance"]
fi_reg_out.to_csv("output_feature_importance_loi_nhuan.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_feature_importance_loi_nhuan.csv")

# --- 7.8 Du doan vs Thuc te (mau 2000 dong) ---
sample_n = min(2000, len(y_te_r))
pred_out = pd.DataFrame({
    "Loi_nhuan_thuc_te": y_te_r.values[:sample_n],
    "Loi_nhuan_du_doan": y_pred_r[:sample_n],
    "Sai_lech": (y_pred_r[:sample_n] - y_te_r.values[:sample_n]).round(2),
})
pred_out.to_csv("output_du_doan_loi_nhuan.csv", index=False, encoding="utf-8-sig")
print("Da luu: output_du_doan_loi_nhuan.csv")

print("\nTat ca file CSV da xuat xong.")
print("HOAN THANH.")
