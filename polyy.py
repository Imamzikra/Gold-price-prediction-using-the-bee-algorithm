import numpy as np
import pandas as pd
import math
import time
import textwrap
import matplotlib.pyplot as plt
import os


# FORMAT FLOAT 

pd.options.display.float_format = "{:.6f}".format


# 1)Input Dataset

df = pd.read_excel("dataset harga emas2.xlsx")

V = df["volume"].astype(float).values
I = df["Nilai Tukar USD"].astype(float).values
Y = df["Harga"].astype(float).values

n = len(Y)
if n < 5:
    raise ValueError("Data terlalu sedikit.")


# 2) STANDARDISASI 

V_mean, V_std = float(V.mean()), float(V.std())
I_mean, I_std = float(I.mean()), float(I.std())

if V_std == 0 or I_std == 0:
    raise ValueError("Std dev Volume atau Inflasi = 0, tidak bisa distandardisasi.")

V_s = (V - V_mean) / V_std
I_s = (I - I_mean) / I_std


# 3) FITUR POLYNOMIAL DEGREE-2 
X = np.column_stack([
    V_s,
    I_s,
    V_s * I_s,
    V_s**2,
    I_s**2
])
dim = X.shape[1] + 1  # 5 koef + intercept


# 4) METRIK 

def predict(theta):
    w = theta[:-1]
    a = theta[-1]
    return a + X @ w

def mse_rp(theta):
    yhat = predict(theta)
    val = float(np.mean((Y - yhat) ** 2))
    if not np.isfinite(val):
        return 1e30
    return val

def rmse_rp(theta):
    return float(math.sqrt(mse_rp(theta)))

def r2_score(y_true, y_hat):
    sse = float(np.sum((y_true - y_hat) ** 2))
    sst = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    return float(1.0 - sse / (sst + 1e-12))


# 5) LEVY FLIGHT 

def levy_step(d, rng, beta=1.5):
    sigma_u = (
        (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)) /
        (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)

    u = rng.normal(0, sigma_u, size=d)
    v = rng.normal(0, 1.0, size=d)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)

def levy_perturb(x, best, rng, alpha=0.05, beta=1.5):
    # umum dipakai: x + alpha * levy * (best - x)
    return x + alpha * levy_step(len(x), rng=rng, beta=beta) * (best - x)


# 6) SAFE PROBS 

def safe_probs(weights):
    w = np.array(weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    s = w.sum()
    if s <= 0.0:
        return np.full(len(w), 1.0 / len(w))

    p = w / s
    p = np.clip(p, 0.0, 1.0)

    ps = p.sum()
    if ps <= 0.0:
        return np.full(len(w), 1.0 / len(w))

    p = p / ps
    #  total tepat = 1
    p[-1] = 1.0 - p[:-1].sum()

    # kalau rounding bikin negatif kecil
    if p[-1] < 0:
        p = np.clip(p, 0.0, None)
        p = p / p.sum()
        p[-1] = 1.0 - p[:-1].sum()

    return p


# 7) PRINT TABEL PARAMETER 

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


# 8) ALGORTIMA ABC DISINI,STAGNANSI RMSE,TRACK ITERASI 1..100 + GALAT

def abc_poly2_vs_is(
    n_bees=300,
    max_iter=1000,
    max_time=100,
    limit=300,
    phi_range=0.30,
    levy_prob=0.20,
    levy_alpha=0.05,
    levy_beta=1.5,
    delta_rmse=0.1,
    patience=10,
    track_iters=100,
    seed=42,
    lower_w=-2.0,
    upper_w= 2.0
):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    # init: w random, intercept dekat mean harga
    pop = rng.uniform(lower_w, upper_w, size=(n_bees, dim))
    pop[:, -1] = rng.normal(loc=float(Y.mean()), scale=float(Y.std()) + 1e-9, size=n_bees)

    trial = np.zeros(n_bees, dtype=int)

    pop_mse = np.array([mse_rp(p) for p in pop], dtype=float)
    best_idx = int(np.argmin(pop_mse))
    best = pop[best_idx].copy()
    best_mse = float(pop_mse[best_idx])

    rmse_prev = None
    stagnan = 0

    rmse_hist = []
    iter_rows = []

    for it in range(1, max_iter + 1):

        # stop max time
        if time.perf_counter() - start >= max_time:
            reason = "Stop: Max Time"
            break

        #  EMPLOYED 
        for i in range(n_bees):
            k = int(rng.integers(0, n_bees - 1))
            if k >= i:
                k += 1

            phi = rng.uniform(-phi_range, phi_range, size=dim)
            v = pop[i] + phi * (pop[i] - pop[k])

            if rng.random() < levy_prob:
                v = levy_perturb(v, best, rng=rng, alpha=levy_alpha, beta=levy_beta)

            # clip w, 
            v[:-1] = np.clip(v[:-1], lower_w, upper_w)
            v[-1] = float(np.clip(
                v[-1],
                float(Y.min()) - 10 * float(Y.std()),
                float(Y.max()) + 10 * float(Y.std())
            ))

            v_mse = mse_rp(v)

            if v_mse < pop_mse[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                trial[i] = 0
            else:
                trial[i] += 1

        #  ONLOOKER 
        inv = 1.0 / (1.0 + pop_mse)
        probs = safe_probs(inv)

        for _ in range(n_bees):
            i = int(rng.choice(n_bees, p=probs))

            k = int(rng.integers(0, n_bees - 1))
            if k >= i:
                k += 1

            phi = rng.uniform(-phi_range, phi_range, size=dim)
            v = pop[i] + phi * (pop[i] - pop[k])

            if rng.random() < levy_prob:
                v = levy_perturb(v, best, rng=rng, alpha=levy_alpha, beta=levy_beta)

            v[:-1] = np.clip(v[:-1], lower_w, upper_w)
            v[-1] = float(np.clip(
                v[-1],
                float(Y.min()) - 10 * float(Y.std()),
                float(Y.max()) + 10 * float(Y.std())
            ))

            v_mse = mse_rp(v)

            if v_mse < pop_mse[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                trial[i] = 0
            else:
                trial[i] += 1

        # SCOUT 
        for i in range(n_bees):
            if trial[i] >= limit:
                pop[i, :-1] = rng.uniform(lower_w, upper_w, size=dim - 1)
                pop[i, -1] = rng.normal(loc=float(Y.mean()), scale=float(Y.std()) + 1e-9)
                pop_mse[i] = mse_rp(pop[i])
                trial[i] = 0

        #  UPDATE BEST
        idx = int(np.argmin(pop_mse))
        if float(pop_mse[idx]) < best_mse:
            best = pop[idx].copy()
            best_mse = float(pop_mse[idx])

        rmse_now = float(math.sqrt(best_mse))
        rmse_hist.append(rmse_now)

        # track iterasi 1..100 + galat
        if it <= track_iters:
            w = best[:-1]
            a = best[-1]
            iter_rows.append([
                it,
                float(a),
                float(w[0]), float(w[1]), float(w[2]), float(w[3]), float(w[4]),
                float(rmse_now)
            ])

        # stop stagnasi rmse
        if rmse_prev is not None:
            if abs(rmse_now - rmse_prev) <= delta_rmse:
                stagnan += 1
            else:
                stagnan = 0

            if stagnan >= patience:
                reason = f"Stop: RMSE(Rp) stagnan |Δ|<= {delta_rmse} selama {patience} iterasi"
                break

        rmse_prev = rmse_now

    else:
        reason = "Stop: Max Iter"
        it = max_iter

    dur = time.perf_counter() - start

    # ===== dataframe iterasi + galat =====
    df_iter = pd.DataFrame(
        iter_rows,
        columns=[
            "Iterasi",
            "Intercept",
            "volume",
            "inflasi (usd)",
            "volume^2",
            "inflasi (usd)^2",
            "volume inflasi (usd)",
            "RMSE (Rp)"
        ]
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

        cols_order = [
            "Iterasi",
            "Intercept",
            "volume",
            "inflasi (usd)",
            "volume^2",
            "volume inflasi (usd)",
            "inflasi (usd)^2",
            "RMSE (Rp)",
            "RMSE_prev",
            "Galat_Delta",
            "Galat_Abs"
        ]
        df_iter = df_iter[cols_order]

    return best, rmse_hist, it, dur, reason, df_iter

if __name__ == "__main__":

    
    # 9) KONFIGURASI FINAL 
    

    EMPLOYED_BEE_FINAL = 300
    MAX_ITER_FINAL     = 1000
    MAX_TIME_FINAL     = 100
    LIMIT_FINAL        = 300
    PHI_RANGE_FINAL    = 0.30

    LEVY_PROB  = 0.20
    LEVY_ALPHA = 0.05
    LEVY_BETA  = 1.5

    DELTA_RMSE = 0.1
    PATIENCE   = 10
    
    # 9A) OUTPUTNYA BERBENTUK TABEL 
   
    experiment_config = [
        (1, 50, 2000),
        (2, 100, 1000),
        (3, 150, 500),
        (4, 200, 200),
        (5, 300, 100),
    ]

    exp_rows = []
    for no, bees, max_iter_exp in experiment_config:
        best_e, _, _, dur_e, _, _ = abc_poly2_vs_is(
            n_bees=bees,
            max_iter=max_iter_exp,
            max_time=MAX_TIME_FINAL,   # batas waktu  (100 detik)
            limit=LIMIT_FINAL,
            phi_range=PHI_RANGE_FINAL,
            levy_prob=LEVY_PROB,
            levy_alpha=LEVY_ALPHA,
            levy_beta=LEVY_BETA,
            delta_rmse=DELTA_RMSE,
            patience=PATIENCE,
            track_iters=0,             # tidak menggunakan tabel track 1-100 iterasi
            seed=42
        )

        w_e = best_e[:-1]
        a_e = best_e[-1]
        y_pred_e = a_e + X @ w_e
        rmse_e = float(np.sqrt(np.mean((Y - y_pred_e) ** 2)))

        exp_rows.append([no, bees, max_iter_exp, float(dur_e), float(rmse_e)])

    df_experiment_46 = pd.DataFrame(exp_rows, columns=[
        "No.",
        "Employed Bee",
        "N-Iterasi",
        "Durasi",
        "RMSE"
    ]).round(6)

    print("\nTabel 4.6 Eksperimen ABC Polynomial")
    print(df_experiment_46.to_string(index=False))

    
    # 9B) JALANKAN (KONFIGURASI FINAL) 
    
    best_f, rmse_hist_f, it_used_f, dur_f, reason_f, df_iter_1_100 = abc_poly2_vs_is(
        n_bees=EMPLOYED_BEE_FINAL,
        max_iter=MAX_ITER_FINAL,
        max_time=MAX_TIME_FINAL,
        limit=LIMIT_FINAL,
        phi_range=PHI_RANGE_FINAL,
        levy_prob=LEVY_PROB,
        levy_alpha=LEVY_ALPHA,
        levy_beta=LEVY_BETA,
        delta_rmse=DELTA_RMSE,
        patience=PATIENCE,
        track_iters=100,
        seed=42
    )

    w_f = best_f[:-1]
    a_f = best_f[-1]

    Y_pred_f = a_f + X @ w_f
    MAE_POLY = float(np.mean(np.abs(Y - Y_pred_f)))
    epsilon = 1e-12
    MAPE_POLY = float(np.mean(np.abs((Y - Y_pred_f) / (Y + epsilon))) * 100)

    print("MAE (Rupiah) =", f"{MAE_POLY:.6f}")
    print("MAPE (%)     =", f"{MAPE_POLY:.6f}")
    RMSE_f = float(np.sqrt(np.mean((Y - Y_pred_f) ** 2)))
    R2_f = r2_score(Y, Y_pred_f)

    
    # 10) PRINT ITERASI 1–100 + GALAT
    
    print("\n=== NILAI KOEFISIEN + GALAT (ITERASI 1–100) ===")
    print(df_iter_1_100.to_string(index=False))

    
    # 11) OUTPUT FORMAT "HASIL BENAR"
    
    print("\nR² (R-Square) :", f"{R2_f:.6f}")
    print("Intercept      :", f"{a_f:.6f}")
    print("---------------------------------")
    print("volume                   :", f"{w_f[0]:.6f}")
    print("inflasi (usd)            :", f"{w_f[1]:.6f}")
    print("volume^2                 :", f"{w_f[2]:.6f}")
    print("volume inflasi (usd)     :", f"{w_f[4]:.6f}")
    print("inflasi (usd)^2          :", f"{w_f[3]:.6f}")

    print("\n=== EVALUASI MODEL POLYNOMIAL + ABC ===")
    print("RMSE =", f"{RMSE_f:.6f}")

    
    # 12) TABEL PARAMETER 
    
    param_data = [
        ("Employed Bee", EMPLOYED_BEE_FINAL),
        ("Iterasi Maksimum", MAX_ITER_FINAL),
        ("Durasi Maksimum (detik)", MAX_TIME_FINAL),
        ("Levy Probability", LEVY_PROB),
        ("Levy Alpha", LEVY_ALPHA),
        ("Iterasi Terpakai", it_used_f),
        ("Durasi Aktual (detik)", dur_f),
        ("Stop Reason", reason_f),
        ("Nilai Galat (RMSE Rupiah)", RMSE_f),
        ("Koefisien Determinasi (R²)", R2_f),
        ("MAE (Rupiah)", MAE_POLY),
        ("MAPE (%)", MAPE_POLY),
        ("Intercept", a_f),
        ("volume", w_f[0]),
        ("inflasi (usd)", w_f[1]),
        ("volume^2", w_f[2]),
        ("volume inflasi (usd)", w_f[4]),
        ("inflasi (usd)^2", w_f[3]),
    ]
    print_param_table(param_data, width=110, no_w=4, param_w=38)

    
    # 13) VISUALISASI SCATTER PLOT & KURVA KONVERGENSI
    
    plt.figure(figsize=(6, 6))
    plt.scatter(Y, Y_pred_f, alpha=0.7)
    plt.plot([Y.min(), Y.max()], [Y.min(), Y.max()], linestyle="--")
    plt.xlabel("Harga Aktual")
    plt.ylabel("Harga Prediksi")
    plt.title("Scatter Harga Aktual vs Prediksi\nABC Polynomial")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(rmse_hist_f)
    plt.xlabel("Iterasi")
    plt.ylabel("RMSE (Rp)")
    plt.title("Kurva Konvergensi RMSE \nABC Polynomial")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    
    # 13) MENYIMPAN HASIL VISUALISASI
    
    output_dir = "hasil_polynomial"
    os.makedirs(output_dir, exist_ok=True)

    # Scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(Y, Y_pred_f, alpha=0.7)
    plt.plot([Y.min(), Y.max()], [Y.min(), Y.max()], linestyle="--")
    plt.xlabel("Harga Aktual")
    plt.ylabel("Harga Prediksi")
    plt.title("Scatter Harga Aktual vs Prediksi\nABC Polynomial")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_polynomial.png"), dpi=300)
    plt.close()

    # Konvergensi RMSE
    plt.figure(figsize=(7, 4))
    plt.plot(rmse_hist_f)
    plt.xlabel("Iterasi")
    plt.ylabel("RMSE (Rp)")
    plt.title("Kurva Konvergensi RMSE\nABC Polynomial")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "konvergensi_rmse_polynomial.png"), dpi=300)
    plt.close()


def get_poly_results():

    best_f, rmse_hist_f, it_used_f, dur_f, reason_f, df_iter_1_100 = abc_poly2_vs_is(
        n_bees=300,
        max_iter=1000,
        max_time=100,
        limit=300,
        phi_range=0.30,
        levy_prob=0.20,
        levy_alpha=0.05,
        levy_beta=1.5,
        delta_rmse=0.1,
        patience=10,
        track_iters=100,
        seed=42
    )

    w_f = best_f[:-1]
    a_f = best_f[-1]

    Y_pred_f = a_f + X @ w_f

    MAE_POLY = float(np.mean(np.abs(Y - Y_pred_f)))
    MAPE_POLY = float(np.mean(np.abs((Y - Y_pred_f) / (Y + 1e-12))) * 100)

    RMSE_f = float(np.sqrt(np.mean((Y - Y_pred_f) ** 2)))
    R2_f = r2_score(Y, Y_pred_f)

    return Y_pred_f, rmse_hist_f, R2_f, RMSE_f, MAE_POLY, MAPE_POLY, w_f, a_f