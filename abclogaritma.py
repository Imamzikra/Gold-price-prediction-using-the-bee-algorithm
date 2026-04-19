import numpy as np
import pandas as pd
import math
import time
import matplotlib.pyplot as plt
import textwrap
import os

pd.options.display.float_format = "{:.6f}".format


# 1) Input Dataset

df = pd.read_excel("dataset harga emas2.xlsx")

Volume = df["volume"].astype(float).values
Usd    = df["Nilai Tukar USD"].astype(float).values
Harga  = df["Harga"].astype(float).values


if np.any(Volume <= 0) or np.any(Usd <= 0):
    raise ValueError("Volume dan Usd harus > 0 untuk transformasi ln().")


# 2) LOG-LINEAR FEATURES

logV = np.log(Volume)
logI = np.log(Usd)

X = np.column_stack([logV, logI])
y = Harga


# 3) MELAKUKAN STANDARDISASI Z-SCORE

X_mean = X.mean(axis=0)
X_std  = X.std(axis=0)
y_mean = y.mean()
y_std  = y.std()

if np.any(X_std == 0) or y_std == 0:
    raise ValueError("Terdapat variabel dengan standar deviasi 0.")

X_s = (X - X_mean) / X_std
y_s = (y - y_mean) / y_std

dim = X_s.shape[1] + 1  # b1,b2,bias


# 4) MSE & FITNESS (STD)

def mse_std(theta, Xs, ys):
    w = theta[:-1]
    b = theta[-1]
    y_hat = Xs @ w + b
    val = float(np.mean((ys - y_hat) ** 2))
    if not np.isfinite(val):
        return 1e30
    return val

def fitness(theta, Xs, ys):
    return 1.0 / (1.0 + mse_std(theta, Xs, ys))


# 5) LEVY (legacy)
# MEMBERIKAN LEVY FLIGT AGAR BISA RANDOM WALK

def levy_flight_step(d, beta=1.5, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    sigma_u = (
        (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)) /
        (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)

    u = rng.normal(0, sigma_u, size=d)
    v = rng.normal(0, 1.0, size=d)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)

def levy_perturb(current, best, alpha=0.005, beta=1.5, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    step = levy_flight_step(len(current), beta=beta, rng=rng)
    return current + alpha * step * (current - best)


# 6) MEMBERIKAN PARAMS -> SKALA ASLI (LOG-LINEAR)

def params_to_real(theta_s):
    w_s = theta_s[:-1]
    b_s = theta_s[-1]
    w_real = (y_std / X_std) * w_s
    bias_real = y_mean + y_std * (b_s - np.sum((X_mean / X_std) * w_s))
    return float(bias_real), w_real.astype(float)

def predict_real(theta_s):
    bias_real, w_real = params_to_real(theta_s)
    return bias_real + w_real[0] * logV + w_real[1] * logI

def rmse_rupiah(theta_s):
    y_pred = predict_real(theta_s)
    return float(np.sqrt(np.mean((Harga - y_pred) ** 2)))

def r2_score(y_true, y_hat):
    sse = np.sum((y_true - y_hat) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - sse / (sst + 1e-12))


# 7) MEMASUKKAN NILAI  PARAMETER KE TABLE 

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


# 8)  ALGORTIMA ABC DISINI,TRACK ITERASI 1..100 + GALAT

def abc_optimize_levy_stop(
    Xs, ys,
    num_sources=30,
    max_cycle=2000,
    max_time_sec=100.0,
    limit=300,
    phi_range=0.08,
    lower=-3.0,
    upper=3.0,
    levy_prob=0.10,
    levy_alpha=0.005,
    levy_beta=1.5,
    delta_rmse_rp=0.1,
    patience=10,
    random_state=42,
    verbose=False,
    log_every=400,
    track_iters=100
):
    rng = np.random.default_rng(random_state)
    start = time.perf_counter()

    pop = rng.uniform(lower, upper, size=(num_sources, dim))
    trial = np.zeros(num_sources, dtype=int)

    fits = np.array([fitness(p, Xs, ys) for p in pop], dtype=float)
    best_idx = int(np.argmax(fits))
    best = pop[best_idx].copy()
    best_fit = float(fits[best_idx])

    mse_history = []
    rmse_rp_history = []

    rmse_prev = None
    stagnan = 0
    stop_reason = None
    cycle_used = 0

    # simpan iterasi 1..track_iters (skala asli)
    iter_rows = []

    for cycle in range(max_cycle):
        cycle_used = cycle + 1

        # STOP: durasi
        elapsed = time.perf_counter() - start
        if elapsed >= max_time_sec:
            stop_reason = f"Stop: durasi >= {max_time_sec} detik"
            break

        # Employed Bees 
        for i in range(num_sources):
            k = i
            while k == i:
                k = rng.integers(0, num_sources)

            phi = rng.uniform(-phi_range, phi_range, size=dim)
            v = pop[i] + phi * (pop[i] - pop[k])

            if rng.random() < levy_prob:
                v = levy_perturb(v, best, alpha=levy_alpha, beta=levy_beta, rng=rng)

            v = np.clip(v, lower, upper)

            if fitness(v, Xs, ys) > fitness(pop[i], Xs, ys):
                pop[i] = v
                trial[i] = 0
            else:
                trial[i] += 1

        # Onlooker Bees 
        fits = np.array([fitness(p, Xs, ys) for p in pop], dtype=float)
        probs = fits / (fits.sum() + 1e-12)
        probs = probs / (probs.sum() + 1e-12)  # normalisasi ulang 

        i = 0
        t = 0
        while t < num_sources:
            if rng.random() < probs[i]:
                t += 1

                k = i
                while k == i:
                    k = rng.integers(0, num_sources)

                phi = rng.uniform(-phi_range, phi_range, size=dim)
                v = pop[i] + phi * (pop[i] - pop[k])

                if rng.random() < levy_prob:
                    v = levy_perturb(v, best, alpha=levy_alpha, beta=levy_beta, rng=rng)

                v = np.clip(v, lower, upper)

                if fitness(v, Xs, ys) > fitness(pop[i], Xs, ys):
                    pop[i] = v
                    trial[i] = 0
                else:
                    trial[i] += 1

            i = (i + 1) % num_sources

        # Scout Bees 
        for i in range(num_sources):
            if trial[i] >= limit:
                pop[i] = rng.uniform(lower, upper, size=dim)
                trial[i] = 0

        #  Update Best 
        fits = np.array([fitness(p, Xs, ys) for p in pop], dtype=float)
        best_idx = int(np.argmax(fits))
        if float(fits[best_idx]) > best_fit:
            best_fit = float(fits[best_idx])
            best = pop[best_idx].copy()

        mse_history.append(mse_std(best, Xs, ys))

        rmse_now = rmse_rupiah(best)
        rmse_rp_history.append(rmse_now)

        # TRACK iterasi 1..track_iters: simpan a,b1,b2 (skala asli) + RMSE
        if cycle_used <= track_iters:
            a_real, w_real = params_to_real(best)
            iter_rows.append([
                cycle_used,
                a_real,
                float(w_real[0]),
                float(w_real[1]),
                float(rmse_now)
            ])

        # STOP: stagnasi RMSE(Rp)
        if rmse_prev is None:
            rmse_prev = rmse_now
            stagnan = 0
        else:
            if abs(rmse_now - rmse_prev) <= delta_rmse_rp:
                stagnan += 1
            else:
                stagnan = 0
            rmse_prev = rmse_now

            if stagnan >= patience:
                stop_reason = f"Stop: RMSE(Rp) stagnan |Δ|<= {delta_rmse_rp} selama {patience} iterasi"
                break

        if verbose and (cycle_used % log_every == 0):
            print(f"Cycle {cycle_used}/{max_cycle} | MSE(std): {mse_history[-1]:.6f} | RMSE(Rp): {rmse_now:.6f}")

    if stop_reason is None:
        stop_reason = f"Stop: mencapai max_iter={max_cycle}"

    total_time = time.perf_counter() - start

    # buat tabel iterasi + galat 
    df_iter = pd.DataFrame(
        iter_rows,
        columns=["Iterasi", "a (Intercept)", "b1 (ln Volume)", "b2 (ln Usd)", "RMSE (Rp)"]
    )

    if not df_iter.empty:
        df_iter["RMSE_prev"] = df_iter["RMSE (Rp)"].shift(1)
        df_iter["Galat_Delta"] = df_iter["RMSE_prev"] - df_iter["RMSE (Rp)"]   # prev - now
        df_iter["Galat_Abs"] = df_iter["Galat_Delta"].abs()

        first_rmse = float(df_iter["RMSE (Rp)"].iloc[0])
        df_iter = df_iter.fillna({
            "RMSE_prev": first_rmse,
            "Galat_Delta": 0.0,
            "Galat_Abs": 0.0
        }).round(6)

        df_iter = df_iter[
            ["Iterasi", "a (Intercept)", "b1 (ln Volume)", "b2 (ln Usd)",
             "RMSE (Rp)", "RMSE_prev", "Galat_Delta", "Galat_Abs"]
        ]

    return best, mse_history, rmse_rp_history, cycle_used, total_time, stop_reason, df_iter

# FUNCTION UNTUK STREAMLIT


def get_log_results():

    EMPLOYED_BEE_FINAL = 300
    MAX_ITER_FINAL     = 1000
    MAX_TIME           = 60

    best_f, mse_hist_f, rmse_rp_hist_f, _, _, _, _ = abc_optimize_levy_stop(
        X_s, y_s,
        num_sources=EMPLOYED_BEE_FINAL,
        max_cycle=MAX_ITER_FINAL,
        max_time_sec=MAX_TIME,
        limit=300,
        phi_range=0.08,
        lower=-3.0,
        upper=3.0,
        levy_prob=0.10,
        levy_alpha=0.005,
        levy_beta=1.5,
        delta_rmse_rp=0.1,
        patience=10,
        random_state=42,
        verbose=False,
        track_iters=0
    )

    y_pred = predict_real(best_f)

    MAE = float(np.mean(np.abs(Harga - y_pred)))
    epsilon = 1e-12
    MAPE = float(np.mean(np.abs((Harga - y_pred) / (Harga + epsilon))) * 100)
    R2 = r2_score(Harga, y_pred)
    RMSE = float(np.sqrt(np.mean((Harga - y_pred) ** 2)))

    return y_pred, rmse_rp_hist_f, R2, RMSE, MAE, MAPE,best_f

if __name__ == "__main__":
    
    # 9) TABEL EKSPERIMEN
    

    bee_list  = [50, 100, 150, 200, 300]
    iter_list = [2000, 1000, 500, 200, 100]

    LEVY_PROB   = 0.10
    LEVY_ALPHA  = 0.005
    LEVY_BETA   = 1.5
    DELTA_RMSE  = 0.1
    PATIENCE    = 10
    MAX_TIME    = 100.0

    rows = []

    for no, (nb, iters) in enumerate(zip(bee_list, iter_list), start=1):

        best, mse_hist, rmse_rp_hist, it_used, dur, reason, _ = abc_optimize_levy_stop(
            X_s, y_s,
            num_sources=nb,
            max_cycle=iters,
            max_time_sec=MAX_TIME,
            limit=300,
            phi_range=0.08,
            lower=-3.0,
            upper=3.0,
            levy_prob=LEVY_PROB,
            levy_alpha=LEVY_ALPHA,
            levy_beta=LEVY_BETA,
            delta_rmse_rp=DELTA_RMSE,
            patience=PATIENCE,
            random_state=42,
            verbose=False,
            track_iters=0
        )

        rows.append({
            "No.": no,
            "Employed Bee": nb,
            "N-iterasi": iters,
            "Durasi": round(dur, 6),
            "RMSE": round(rmse_rupiah(best), 6)
        })

    df_exp = pd.DataFrame(rows)
    print(df_exp.to_string(index=False))

# 10) FINAL RUN + CETAK GALAT ITERASI 1-100

    EMPLOYED_BEE_FINAL = 300
    MAX_ITER_FINAL     = 1000

    best_f, mse_hist_f, rmse_rp_hist_f, it_used_f, dur_f, reason_f, df_iter_1_100 = abc_optimize_levy_stop(
         X_s, y_s,
        num_sources=EMPLOYED_BEE_FINAL,
        max_cycle=MAX_ITER_FINAL,
        max_time_sec=MAX_TIME,
        limit=300,
        phi_range=0.08,
        lower=-3.0,
        upper=3.0,
        levy_prob=LEVY_PROB,
        levy_alpha=LEVY_ALPHA,
        levy_beta=LEVY_BETA,
        delta_rmse_rp=DELTA_RMSE,
        patience=PATIENCE,
        random_state=42,
        verbose=False,
         track_iters=100
)

    print("\n=== NILAI a, b1, b2 + GALAT (ITERASI 1–100) ===")
    print(df_iter_1_100.to_string(index=False))

    bias_real, w_real = params_to_real(best_f)
    y_pred = predict_real(best_f)
    MAE_LOG = float(np.mean(np.abs(Harga - y_pred)))

    epsilon = 1e-12
    MAPE_LOG = float(np.mean(np.abs((Harga - y_pred) / (Harga + epsilon))) * 100)

    print("MAE (Rupiah) =", f"{MAE_LOG:.6f}")
    print("MAPE (%)     =", f"{MAPE_LOG:.6f}")

    R2 = r2_score(Harga, y_pred)
    RMSE_RP = float(np.sqrt(np.mean((Harga - y_pred) ** 2)))
    RMSE_STD = float(math.sqrt(mse_std(best_f, X_s, y_s)))

    param_data = [
        ("Employed Bee", EMPLOYED_BEE_FINAL),
        ("Iterasi Maksimum", MAX_ITER_FINAL),
        ("Durasi Maksimum (detik)", MAX_TIME),
        ("Levy Probability", LEVY_PROB),
        ("Levy Alpha", LEVY_ALPHA),
        ("Levy Beta", LEVY_BETA),
        ("Iterasi Terpakai", it_used_f),
        ("Durasi Aktual (detik)", dur_f),
        ("Stop Reason", reason_f),
        ("Nilai Galat (RMSE_std)", RMSE_STD),
        ("Nilai Galat (RMSE Rupiah)", RMSE_RP),
        ("Koefisien Determinasi (R²)", R2),
        ("MAE (Rupiah)", MAE_LOG),
        ("MAPE (%)", MAPE_LOG),
        ("a (Intercept)", bias_real),
        ("b1 (ln Volume)", w_real[0]),
        ("b2 (ln Usd)", w_real[1]),
]
    print_param_table(param_data, width=110, no_w=4, param_w=38)

    print("\n=== KESIMPULAN OTOMATIS ===\n")
    print("Model regresi log-linear (skala asli):")
    print(f"Ŷ = {bias_real:.6f} + ({w_real[0]:.6f})*ln(Volume) + ({w_real[1]:.6f})*ln(Usd)\n")
    print(f"R² = {R2:.4f} (Model menjelaskan {R2*100:.2f}% variasi data)")
    print(f"RMSE (Rp) = {RMSE_RP:.6f}\n")
    print(f"Optimasi berhenti karena: {reason_f}")
    print(f"Durasi komputasi: {dur_f:.6f} detik")
    
    # 11) VISUALISAI SCATTER PLOT & KONVERGENSI 
    

    output_dir = "hasil_log"
    os.makedirs(output_dir, exist_ok=True)

    # Scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(Harga, y_pred, alpha=0.7)
    plt.plot([Harga.min(), Harga.max()],
             [Harga.min(), Harga.max()],
            linestyle="--")
    plt.xlabel("Harga Aktual")
    plt.ylabel("Harga Prediksi")
    plt.title("Scatter Harga Aktual vs Prediksi\nABC Log-Linear")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_log.png"), dpi=300)
    plt.close()

    # MSE Std
    plt.figure(figsize=(7, 4))
    plt.plot(mse_hist_f)
    plt.xlabel("Iterasi")
    plt.ylabel("MSE (Std)")
    plt.title("Kurva Konvergensi MSE (Std)\nABC Log-Linear")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "konvergensi_mse_log.png"), dpi=300)
    plt.close()

    # RMSE Rp
    plt.figure(figsize=(7, 4))
    plt.plot(rmse_rp_hist_f)
    plt.xlabel("Iterasi")
    plt.ylabel("RMSE (Rp)")
    plt.title("Kurva Konvergensi RMSE (Rp)\nABC Log-Linear")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "konvergensi_rmse_log.png"), dpi=300)
    plt.close()

    print("\nSemua grafik Log-Linear berhasil disimpan di folder:", output_dir)

    