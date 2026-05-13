import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap

embeddings = np.load("embeddings.npy", allow_pickle=True).item()

langs = ["en", "tr", "de", "it"]
all_vecs = np.vstack([embeddings[lang] for lang in langs])  # (28, 384)

# --- KAÇ BİLEŞEN %80 VARYANS AÇIKLIYOR ---
pca_full = PCA()
pca_full.fit(all_vecs)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
n_80 = np.argmax(cumulative >= 0.80) + 1
n_90 = np.argmax(cumulative >= 0.90) + 1
print(f"%80 varyans için gereken bileşen sayısı: {n_80}")
print(f"%90 varyans için gereken bileşen sayısı: {n_90}")
print(f"İlk 3 bileşen açıklanan varyans: {pca_full.explained_variance_ratio_[:3]}")
print(f"İlk 3 bileşen toplam: {cumulative[2]:.3f}")
print(f"İlk 10 bileşen toplam: {cumulative[9]:.3f}")
print(f"İlk 20 bileşen toplam: {cumulative[19]:.3f}")

# --- 3 BOYUTLU GÖRSELLEŞTİRME (PCA ve Isomap) ---
pca_3 = PCA(n_components=3)
pca_result = pca_3.fit_transform(all_vecs)

isomap = Isomap(n_neighbors=4, n_components=3)
iso_result = isomap.fit_transform(all_vecs)

def split_by_lang(matrix):
    return {lang: matrix[i*7:(i+1)*7] for i, lang in enumerate(langs)}

pca_data = split_by_lang(pca_result)
iso_data = split_by_lang(iso_result)

colors = {"en": "cyan", "tr": "red", "de": "yellow", "it": "white"}

gun_etiketleri = {
    "en": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun",""],
    "tr": ["Pzt","Sal","Çar","Per","Cum","Cmt","Paz",""],
    "de": ["Mo","Di","Mi","Do","Fr","Sa","So",""],
    "it": ["Lun","Mar","Mer","Gio","Ven","Sab","Dom",""]
}

for method_name, data_dict in [("PCA", pca_data), ("Isomap", iso_data)]:
    fig = go.Figure()

    for lang in langs:
        pts = data_dict[lang]
        pts_closed = np.vstack([pts, pts[0]])

        fig.add_trace(go.Scatter3d(
            x=pts_closed[:, 0],
            y=pts_closed[:, 1],
            z=pts_closed[:, 2],
            mode='lines+markers+text',
            name=f'{lang.upper()}',
            line=dict(color=colors[lang], width=4),
            marker=dict(size=5),
            text=gun_etiketleri[lang],
            textposition="top center",
            textfont=dict(color="white", size=9)
        ))

    fig.update_layout(
        title=f"Haftanın Günleri — {method_name}",
        template="plotly_dark",
        paper_bgcolor='black',
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data'
        ),
        margin=dict(l=0, r=0, b=0, t=50)
    )
    fig.show()