import glob, os, sys, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
root = sys.argv[1]
X, y, g = [], [], []
for d in sorted(glob.glob(os.path.join(root, "*_2025*"))):
    for f in glob.glob(os.path.join(d, "*.csv")):
        df = pd.read_csv(f)
        if df.shape[1] != 64 or len(df) == 0: continue
        X.append(df.iloc[:, 1:].to_numpy(np.float32)); y += df.iloc[:, 0].astype(str).tolist(); g += [os.path.basename(d)] * len(df)
X = np.vstack(X); y = np.array(y); g = np.array(g)
print("muestras", X.shape, "usuarios", len(set(g)), "clases", len(set(y)))
dup = pd.DataFrame(X).round(3).duplicated().mean(); print(f"duplicados (redondeo 1e-3): {dup:.1%}")
def norm(X):
    P = X.reshape(-1, 21, 3).copy(); P -= P[:, :1, :]
    s = np.linalg.norm(P[:, 9, :2], axis=1, keepdims=True) + 1e-6
    return (P / s[:, :, None]).reshape(len(X), -1)
for name, F in [("crudo", X), ("normalizado muneca/escala", norm(X))]:
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=.2, random_state=42, stratify=y)
    m = RandomForestClassifier(250, n_jobs=-1, random_state=42).fit(Xtr, ytr)
    print(f"[{name}] split aleatorio acc={accuracy_score(yte, m.predict(Xte)):.3f}")
    accs = []
    for u in sorted(set(g)):
        tr, te = g != u, g == u
        m = RandomForestClassifier(150, n_jobs=-1, random_state=42).fit(F[tr], y[tr])
        accs.append(accuracy_score(y[te], m.predict(F[te])))
    print(f"[{name}] leave-one-user-out acc media={np.mean(accs):.3f} min={np.min(accs):.3f} max={np.max(accs):.3f}")
    if name == "crudo":
        Fm = F.reshape(-1, 21, 3).copy(); Fm[:, :, 0] = 1 - Fm[:, :, 0]
        m = RandomForestClassifier(250, n_jobs=-1, random_state=42).fit(Xtr, ytr)
        _, Xte_m, _, _ = train_test_split(Fm.reshape(len(F), -1), y, test_size=.2, random_state=42, stratify=y)
        print(f"[crudo] mismo test con imagen espejada (API web) acc={accuracy_score(yte, m.predict(Xte_m)):.3f}")
