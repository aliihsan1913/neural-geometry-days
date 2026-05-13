import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from scipy.linalg import svd
from scipy.interpolate import interp1d

# --- 1. VERİLERİ YÜKLE ---
try:
    embeddings = np.load("embeddings.npy", allow_pickle=True).item()
except FileNotFoundError:
    print("HATA: 'embeddings.npy' bulunamadı! Önce embedding extraction scriptini çalıştır.")
    exit()

langs = ["en", "tr", "de", "it"]
all_vecs = np.vstack([embeddings[lang] for lang in langs])

# --- 2. PCA VE HİZALAMA (SVD) ---
pca = PCA(n_components=3)
pca_result = pca.fit_transform(all_vecs)
pca_data = {lang: pca_result[i * 7:(i + 1) * 7] for i, lang in enumerate(langs)}


def align_manifold(source, target):
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    s_c, t_c = source - mu_s, target - mu_t
    M = s_c.T @ t_c
    U, S, Vt = svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    return s_c @ R


en_pca = pca_data["en"]
aligned_results = {"en": en_pca - en_pca.mean(axis=0)}
for lang in ["tr", "de", "it"]:
    aligned_results[lang] = align_manifold(pca_data[lang], en_pca)


# --- 3. YUMUŞATMA (SMOOTHING) ---
def smooth_manifold(points, num_samples=100):
    pts = np.vstack([points, points[0]])
    t = np.linspace(0, 1, len(pts))
    t_new = np.linspace(0, 1, num_samples)
    fx = interp1d(t, pts[:, 0], kind='quadratic')
    fy = interp1d(t, pts[:, 1], kind='quadratic')
    fz = interp1d(t, pts[:, 2], kind='quadratic')
    return fx(t_new), fy(t_new), fz(t_new)


# --- 4. GÖRSELLEŞTİRME ---
fig = go.Figure()
colors = {"en": "#00f2ff", "tr": "#ff007f", "de": "#ccff00", "it": "#ffffff"}
labels = {
    "en": ["Mon(1)", "Tue(2)", "Wed(3)", "Thu(4)", "Fri(5)", "Sat(6)", "Sun(7)"],
    "tr": ["Pzt(1)", "Sal(2)", "Çar(3)", "Per(4)", "Cum(5)", "Cmt(6)", "Paz(7)"],
    "de": ["Mon(1)", "Die(2)", "Mit(3)", "Don(4)", "Fre(5)", "Sam(6)", "Son(7)"],
    "it": ["Lun(1)", "Mar(2)", "Mer(3)", "Gio(4)", "Ven(5)", "Sab(6)", "Dom(7)"]
}

for lang in langs:
    pts = aligned_results[lang]
    sx, sy, sz = smooth_manifold(pts)

    # Neon Hat
    fig.add_trace(go.Scatter3d(
        x=sx, y=sy, z=sz, mode='lines',
        line=dict(color=colors[lang], width=6), opacity=0.4,
        name=f'{lang.upper()} Manifold'
    ))

    # Noktalar ve 1-7 Etiketleri
    fig.add_trace(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode='markers+text',
        marker=dict(color=colors[lang], size=5),
        text=labels[lang],
        textposition="top center",
        textfont=dict(size=9, color="white"),
        name=f'{lang.upper()} Nodes'
    ))

fig.update_layout(
    template="plotly_dark",
    scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), aspectmode='data'),
    title="Neural Geometry: Cross-Lingual Comparison (EN, TR, DE, IT)"
)
fig.show()