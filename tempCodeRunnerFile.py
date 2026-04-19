import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import math
import time
import textwrap

# ============================================================
# DISPLAY FORMAT 
# ============================================================
pd.options.display.float_format = "{:.6f}".format

# ============================================================
# 1) LOAD DATA
# ============================================================
df = pd.read_excel("dataset harga emas2.xlsx")

Volume = df["volume"].astype(float).values
Usd    = df["Nilai Tukar USD"].astype(float).values
Harga  = df["Harga"].astype(float).values

X = np.column_stack([Volume, Usd])
y = Harga

# ============================================================
# 2) STANDARDISASI Z-SCORE
# ============================================================
X_mean = X.mean(axis=0)
X_std  = X.std(axis=0)
y_mean = y.mean()
y_std  = y.std()

if np.any(X_std == 0) or y_std == 0:
    raise ValueError("Standar deviasi 0 terdeteksi, tidak bisa distandardisasi.")

X_s = (X - X_mean) / X_std
y_s = (y - y_mean) / y_std

dim = X_s.shape[1] + 1  # b1, b2, bias

# ============================================================
# 3) ERROR & FITNESS (STD)
# ============================================================
def mse_std(theta, Xs, ys):
    w = theta[:-1]
    b = theta[-1]
    val = float(np.mean((ys - (Xs @ w + b)) ** 2))
    if not np.isfinite(val):
        return 1e30
    return val

def rmse_std(theta, Xs, ys):
    return math.sqrt(mse_std(theta, Xs, ys))

def fitness_from_mse(mse_val):
    return 1.0 / (1.0 + mse_val)

# ============================================================
# 4) LEVY FLIGHT (Mantegna) 
# ============================================================
def levy_step(d, rng, beta=1.5):
    sigma_u = (
        (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)) /
        (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = rng.normal(0, sigma_u, size=d)
    v = rng.normal(0, 1.0, size=d)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)

def levy_perturb(x, best, rng, alpha=0.005, beta=1.5):
    return x + alpha * levy_step(len(x), rng=rng, beta=beta) * (best - x)

# ============================================================
# 5) KONVERSI PARAMETER KE SKALA ASLI
# ============================================================
def params_to_real(theta):
    w_s = theta[:-1]
    b_s = theta[-1]
    w_real = (y_std / X_std) * w_s
    bias_real = y_mean + y_std * (b_s - np.sum((X_mean / X_std) * w_s))
    return float(bias_real), w_real.astype(float)

def rmse_rupiah(theta):
    bias, w = params_to_real(theta)
    y_pred = bias + w[0] * Volume + w[1] * Usd
    return float(np.sqrt(np.mean((Harga - y_pred) ** 2)))

def r2_score(y_true, y_hat):
    return float(1 - np.sum((y_true - y_hat) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12))

# ============================================================
# 6) PROBABILITAS 
# ============================================================
def safe_probs(weights):
    w = np.array(weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    s = w.sum()
    if s <= 0:
        return np.full(len(w), 1.0 / len(w))

    p = w / s
    p = np.clip(p, 0.0, 1.0)

    ps = p.sum()
    if ps <= 0:
        return np.full(len(w), 1.0 / len(w))

    p = p / ps
    p[-1] = 1.0 - p[:-1].sum()

    if p[-1] < 0:
        p = np.clip(p, 0.0, None)
        p = p / p.sum()
        p[-1] = 1.0 - p[:-1].sum()

    return p

# ============================================================
# 7) PRINT TABEL PARAMETER 
# ============================================================
def format_value(v):
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):,.6f}"
    return str(v)

def print_param_table(param_data, width=110, no_w=4, param_w=38):
    value_w = width - (no_w + 1) - (param_w + 1)

    print("\n=== PARAMETER ABC (KONFIGURASI FINAL) ===")
    print("-" * width)
    print(f"{'No':<{no_w}} {'Parameter':<{param_w}} {'Nilai':<{value_w}}")
    print("-" * width)

    for i, (p, v) in enumerate(param_data, 1):
        val = format_value(v)
        wrapped = textwrap.wrap(val, width=value_w) or [""]

        print(f"{i:<{no_w}} {p:<{param_w}} {wrapped[0]:<{value_w}}")
        for line in wrapped[1:]:
            print(f"{'':<{no_w}} {'':<{param_w}} {line:<{value_w}}")

    print("-" * width)

# ============================================================
# 8) ABC + STOP STAGNASI RMSE(Rp) + TRACK 1..100 + GALAT
# ============================================================
def abc_linear(
    Xs, ys,
    n_bees=300,
    max_iter=1000,
    max_time=100,
    limit=300,
    phi_range=0.08,
    lower=-3.0,
    upper=3.0,
    levy_prob=0.1,
    levy_alpha=0.005,
    levy_beta=1.5,
    delta_rmse=0.1,
    patience=10,
    track_iters=100,
    seed=42
):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    pop = rng.uniform(lower, upper, size=(n_bees, dim))
    trial = np.zeros(n_bees, dtype=int)

    pop_mse = np.array([mse_std(p, Xs, ys) for p in pop], dtype=float)
    pop_fit = np.array([fitness_from_mse(mv) for mv in pop_mse], dtype=float)

    best_idx = int(np.argmax(pop_fit))
    best = pop[best_idx].copy()
    best_mse = float(pop_mse[best_idx])

    rmse_prev = None
    stagnan = 0

    mse_hist = []
    rmse_rp_hist = []
    iter_rows = []

    stop_reason = None
    it_used = 0

    for it in range(1, max_iter + 1):
        it_used = it

        # STOP: max time
        if time.perf_counter() - start >= max_time:
            stop_reason = "Stop: Max Time"
            break

        # ===== EMPLOYED =====
        for i in range(n_bees):
            k = int(rng.integers(0, n_bees - 1))
            if k >= i:
                k += 1

            v = pop[i] + rng.uniform(-phi_range, phi_range, dim) * (pop[i] - pop[k])

            if rng.random() < levy_prob:
                v = levy_perturb(v, best, rng=rng, alpha=levy_alpha, beta=levy_beta)

            v = np.clip(v, lower, upper)
            v_mse = mse_std(v, Xs, ys)
            v_fit = fitness_from_mse(v_mse)

            if v_fit > pop_fit[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                pop_fit[i] = v_fit
                trial[i] = 0
            else:
                trial[i] += 1

        # ===== ONLOOKER (choice stable) =====
        probs = safe_probs(pop_fit)
        for _ in range(n_bees):
            i = int(rng.choice(n_bees, p=probs))

            k = int(rng.integers(0, n_bees - 1))
            if k >= i:
                k += 1

            v = pop[i] + rng.uniform(-phi_range, phi_range, dim) * (pop[i] - pop[k])

            if rng.random() < levy_prob:
                v = levy_perturb(v, best, rng=rng, alpha=levy_alpha, beta=levy_beta)

            v = np.clip(v, lower, upper)
            v_mse = mse_std(v, Xs, ys)
            v_fit = fitness_from_mse(v_mse)

            if v_fit > pop_fit[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                pop_fit[i] = v_fit
                trial[i] = 0
            else:
                trial[i] += 1

        # ===== SCOUT =====
        for i in range(n_bees):
            if trial[i] >= limit:
                pop[i] = rng.uniform(lower, upper, size=dim)
                pop_mse[i] = mse_std(pop[i], Xs, ys)
                pop_fit[i] = fitness_from_mse(pop_mse[i])
                trial[i] = 0

        # ===== UPDATE GLOBAL BEST =====
        idx = int(np.argmax(pop_fit))
        if float(pop_mse[idx]) < best_mse:
            best = pop[idx].copy()
            best_mse = float(pop_mse[idx])

        mse_hist.append(best_mse)

        rmse_now = rmse_rupiah(best)
        rmse_rp_hist.append(rmse_now)

        # track iterasi 1..track_iters (koef skala asli)
        if it <= track_iters:
            a_real, w_real = params_to_real(best)
            iter_rows.append([it, a_real, float(w_real[0]), float(w_real[1]), float(rmse_now)])

        # STOP: stagnasi RMSE(Rp)
        if rmse_prev is not None:
            if abs(rmse_now - rmse_prev) <= delta_rmse:
                stagnan += 1
            else:
                stagnan = 0

            if stagnan >= patience:
                stop_reason = f"Stop: RMSE(Rp) stagnan |Δ|<= {delta_rmse} selama {patience} iterasi"
                break

        rmse_prev = rmse_now

    if stop_reason is None:
        stop_reason = f"Stop: mencapai max_iter={max_iter}"

    dur = time.perf_counter() - start

    # ===== DF ITERASI + GALAT =====
    df_iter = pd.DataFrame(
        iter_rows,
        columns=["Iterasi", "a (Intercept)", "b1 (Volume)", "b2 (Usd)", "RMSE (Rp)"]
    )

    if not df_iter.empty:
        df_iter["RMSE_prev"] = df_iter["RMSE (Rp)"].shift(1)
        df_iter["Galat_Delta"] = df_iter["RMSE_prev"] - df_iter["RMSE (Rp)"]
        df_iter["Galat_Abs"] = df_iter["Galat_Delta"].abs()

        first_rmse = float(df_iter["RMSE (Rp)"].iloc[0])
        df_iter = df_iter.fillna({
            "RMSE_prev": first_rmse,
            "Galat_Delta": 0.0,
            "Galat_Abs": 0.0
        }).round(6)

        df_iter = df_iter[[
            "Iterasi", "a (Intercept)", "b1 (Volume)", "b2 (Usd)",
            "RMSE (Rp)", "RMSE_prev", "Galat_Delta", "Galat_Abs"
        ]]

    return best, mse_hist, rmse_rp_hist, it_used, dur, stop_reason, df_iter

if __name__ == "__main__":

    # ============================================================
    # 9) HASIL RUNNING PROGRAM (Eksperimen Parameter) 
    # ============================================================

    bee_list  = [50, 100, 150, 200, 300]
    iter_list = [2000, 1000, 500, 200, 100]

    rows = []

    for no, (nb, iters) in enumerate(zip(bee_list, iter_list), start=1):

        best, _, _, it_used, dur, reason, _ = abc_linear(
            Xs=X_s, ys=y_s,
            n_bees=nb,
            max_iter=iters,
            max_time=100,
            limit=300,
            phi_range=0.08,
            levy_prob=0.1,
            levy_alpha=0.005,
            delta_rmse=0.1,
            patience=10,
            track_iters=0,
            seed=42
        )

        rows.append({
            "No.": no,
            "Employed Bee": nb,
            "N-iterasi": iters,
            "Durasi": round(dur, 6),
            "RMSE": round(rmse_rupiah(best), 6)
        })

    df_exp = pd.DataFrame(rows)

    print("\n=== Tabel 4.1 Hasil Eksperimen Employed Bee ===")
    print(df_exp.to_string(index=False))
# ============================================================
# 10) FINAL RUN  + TABLE + KESIMPULAN
# ============================================================
EMPLOYED_BEE_FINAL = 300
MAX_ITER_FINAL = 1000
MAX_TIME_FINAL = 60

best_f, mse_hist_f, rmse_rp_hist_f, it_used_f, dur_f, reason_f, df_iter_1_100 = abc_linear(
    Xs=X_s, ys=y_s,
    n_bees=EMPLOYED_BEE_FINAL,
    max_iter=MAX_ITER_FINAL,
    max_time=MAX_TIME_FINAL,
    limit=300,
    phi_range=0.08,
    levy_prob=0.1,
    levy_alpha=0.005,
    delta_rmse=0.1,
    patience=10,
    track_iters=100,
    seed=42
)

bias_f, w_f = params_to_real(best_f)
y_pred_f = bias_f + w_f[0] * Volume + w_f[1] * Usd
MAE_F = float(np.mean(np.abs(Harga - y_pred_f)))

# Hindari pembagian nol pada MAPE
epsilon = 1e-12
MAPE_F = float(np.mean(np.abs((Harga - y_pred_f) / (Harga + epsilon))) * 100)

print("MAE (Rupiah) =", f"{MAE_F:.6f}")
print("MAPE (%)     =", f"{MAPE_F:.6f}")
RMSE_STD_F = rmse_std(best_f, X_s, y_s)
RMSE_RP_F  = float(np.sqrt(np.mean((Harga - y_pred_f) ** 2)))
R2_F = r2_score(Harga, y_pred_f)

print("\n=== NILAI a, b1, b2 + GALAT (ITERASI 1–100) ===")
print(df_iter_1_100.to_string(index=False))

param_data = [
    ("Employed Bee", EMPLOYED_BEE_FINAL),
    ("Iterasi Maksimum", MAX_ITER_FINAL),
    ("Durasi Maksimum (detik)", MAX_TIME_FINAL),
    ("Levy Probability", 0.1),
    ("Levy Alpha", 0.005),
    ("Iterasi Terpakai", it_used_f),
    ("Durasi Aktual (detik)", dur_f),
    ("Stop Reason", reason_f),
    ("Nilai Galat (RMSE_std)", RMSE_STD_F),
    ("Nilai Galat (RMSE Rupiah)", RMSE_RP_F),
    ("MAE (Rupiah)", MAE_F),
    ("MAPE (%)", MAPE_F),
    ("Koefisien Determinasi (R²)", R2_F),
    ("a (Intercept)", bias_f),
    ("b1 (Volume)", w_f[0]),
    ("b2 (Usd)", w_f[1]),
]
print_param_table(param_data, width=110, no_w=4, param_w=38)

print("\n=== KESIMPULAN OTOMATIS ===\n")
print("Model regresi linear (skala asli):")
print(f"Ŷ = {bias_f:.6f} + ({w_f[0]:.6f})*Volume + ({w_f[1]:.6f})*Usd\n")
print(f"R² = {R2_F:.4f} (Model menjelaskan {R2_F*100:.2f}% variasi data)")
print(f"RMSE (Rp) = {RMSE_RP_F:.6f}\n")
print(f"Optimasi berhenti karena: {reason_f}")
print(f"Durasi komputasi: {dur_f:.6f} detik")

# ============================================================
# 11) VISUALISASI & AUTO SAVE GAMBAR
# ============================================================

# Buat folder output jika belum ada
output_dir = "hasil_linear"
os.makedirs(output_dir, exist_ok=True)

# ===================== SCATTER PLOT ======================
plt.figure(figsize=(6, 6))
plt.scatter(Harga, y_pred_f, alpha=0.7)
plt.plot([Harga.min(), Harga.max()],
         [Harga.min(), Harga.max()],
         linestyle="--")
plt.xlabel("Harga Aktual")
plt.ylabel("Harga Prediksi")
plt.title("Scatter Harga Aktual vs Prediksi\nABC Linear")
plt.grid(True)
plt.tight_layout()

plt.savefig(os.path.join(output_dir, "scatter_linear.png"), dpi=300)
plt.close()

# ===================== KONVERGENSI MSE (STD) ======================
plt.figure(figsize=(7, 4))
plt.plot(mse_hist_f)
plt.xlabel("Iterasi")
plt.ylabel("MSE (Standardisasi)")
plt.title("Kurva Konvergensi MSE (Std)\nABC Linear")
plt.grid(True)
plt.tight_layout()

plt.savefig(os.path.join(output_dir, "konvergensi_mse_linear.png"), dpi=300)
plt.close()

# ===================== KONVERGENSI RMSE (Rp) ======================
plt.figure(figsize=(7, 4))
plt.plot(rmse_rp_hist_f)
plt.xlabel("Iterasi")
plt.ylabel("RMSE (Rp)")
plt.title("Kurva Konvergensi RMSE (Rp)\nABC Linear")
plt.grid(True)
plt.tight_layout()

plt.savefig(os.path.join(output_dir, "konvergensi_rmse_linear.png"), dpi=300)
plt.close()

def get_linear_results():
    return y_pred_f, rmse_rp_hist_f, R2_F, RMSE_RP_F, MAE_F, MAPE_F