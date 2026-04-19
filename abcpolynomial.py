import numpy as np
import pandas as pd
import math
import time

# ============================================================
# GLOBAL FIXED SEED (SUPER DETERMINISTIK)
# ============================================================
np.random.seed(42)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_excel("Dataset emas baru.xlsx")

V = df["Volume"].astype(float).values
I = df["Inflasi(Usd)"].astype(float).values
Y = df["Harga"].astype(float).values

# ============================================================
# POLYNOMIAL FEATURES
# ============================================================

X = np.column_stack([
    V,
    I,
    V**2,
    I**2,
    V * I
])

# ============================================================
# STANDARDISASI Z-SCORE
# ============================================================

X_mean = X.mean(axis=0)
X_std  = X.std(axis=0)

Y_mean = Y.mean()
Y_std  = Y.std()

X_s = (X - X_mean) / X_std
Y_s = (Y - Y_mean) / Y_std

dim = X_s.shape[1] + 1

# ============================================================
# METRIK
# ============================================================
def predict(theta):
    w = theta[:-1]
    b = theta[-1]
    return b + X_s @ w


def mse(theta):
    w = theta[:-1]
    b = theta[-1]
    yhat = b + X_s @ w
    return np.mean((Y_s - yhat) ** 2)

def rmse(theta):
    return float(np.sqrt(mse(theta)))

def r2_score(y_true, y_hat):
    sse = np.sum((y_true - y_hat) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - sse / (sst + 1e-12))

# ============================================================
# LEVY FLIGHT
# ============================================================

def levy_step(d, beta=1.5):
    sigma_u = (
        (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)) /
        (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)

    u = np.random.normal(0, sigma_u, size=d)
    v = np.random.normal(0, 1.0, size=d)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)

def levy_perturb(x, best, alpha=0.05, beta=1.5):
    return x + alpha * levy_step(len(x), beta) * (best - x)

# ============================================================
# ABC POLYNOMIAL (FULL DETERMINISTIK)
# ============================================================

def abc_poly():

    # RESET SEED SETIAP KALI DIPANGGIL
    np.random.seed(42)

    n_bees = 300
    max_iter = 1000
    max_time = 100
    limit = 300
    phi_range = 0.30
    levy_prob = 0.20
    levy_alpha = 0.05
    levy_beta = 1.5
    delta_rmse = 0.1
    patience = 10

    start = time.perf_counter()

    lower_w = -3
    upper_w =  3

    pop = np.random.uniform(lower_w, upper_w, size=(n_bees, dim))
    pop[:, -1] = np.random.uniform(-1, 1, size=n_bees)

    trial = np.zeros(n_bees)
    pop_mse = np.array([mse(p) for p in pop])

    best_idx = np.argmin(pop_mse)
    best = pop[best_idx].copy()
    best_mse = pop_mse[best_idx]

    rmse_prev = None
    stagnan = 0
    rmse_hist = []

    for it in range(max_iter):

        if time.perf_counter() - start >= max_time:
            break

        # EMPLOYED
        for i in range(n_bees):

            k = np.random.randint(0, n_bees - 1)
            if k >= i:
                k += 1

            phi = np.random.uniform(-phi_range, phi_range, dim)
            v = pop[i] + phi * (pop[i] - pop[k])

            if np.random.rand() < levy_prob:
                v = levy_perturb(v, best, levy_alpha, levy_beta)

            v[:-1] = np.clip(v[:-1], lower_w, upper_w)

            v_mse = mse(v)

            if v_mse < pop_mse[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                trial[i] = 0
            else:
                trial[i] += 1

        # ONLOOKER
        inv = 1.0 / (1.0 + pop_mse)
        probs = inv / inv.sum()

        for _ in range(n_bees):

            i = np.random.choice(n_bees, p=probs)

            k = np.random.randint(0, n_bees - 1)
            if k >= i:
                k += 1

            phi = np.random.uniform(-phi_range, phi_range, dim)
            v = pop[i] + phi * (pop[i] - pop[k])

            if np.random.rand() < levy_prob:
                v = levy_perturb(v, best, levy_alpha, levy_beta)

            v[:-1] = np.clip(v[:-1], lower_w, upper_w)

            v_mse = mse(v)

            if v_mse < pop_mse[i]:
                pop[i] = v
                pop_mse[i] = v_mse
                trial[i] = 0
            else:
                trial[i] += 1

        # SCOUT
        for i in range(n_bees):
            if trial[i] >= limit:
                pop[i] = np.random.uniform(lower_w, upper_w, size=dim)
                pop_mse[i] = mse(pop[i])
                trial[i] = 0

        idx = np.argmin(pop_mse)
        if pop_mse[idx] < best_mse:
            best = pop[idx].copy()
            best_mse = pop_mse[idx]

        rmse_now = np.sqrt(best_mse)
        rmse_hist.append(rmse_now)

        if rmse_prev is not None:
            if abs(rmse_now - rmse_prev) <= delta_rmse:
                stagnan += 1
            else:
                stagnan = 0

            if stagnan >= patience:
                break

        rmse_prev = rmse_now

    return best, rmse_hist

# ============================================================
# STREAMLIT FUNCTION
# ============================================================

def params_to_real(theta_s):

    w_s = theta_s[:-1]
    b_s = theta_s[-1]

    w_real = (Y_std / X_std) * w_s
    bias_real = Y_mean + Y_std * (b_s - np.sum((X_mean / X_std) * w_s))

    return float(bias_real), w_real.astype(float)


def get_poly_results():

    best, rmse_hist = abc_poly()

    bias_real, w_real = params_to_real(best)

    Y_pred = bias_real + X @ w_real

    MAE = float(np.mean(np.abs(Y - Y_pred)))
    MAPE = float(np.mean(np.abs((Y - Y_pred) / (Y + 1e-12))) * 100)
    RMSE = float(np.sqrt(np.mean((Y - Y_pred) ** 2)))
    R2 = r2_score(Y, Y_pred)

    return Y_pred, rmse_hist, R2, RMSE, MAE, MAPE, best