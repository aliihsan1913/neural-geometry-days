import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

embeddings = np.load("embeddings.npy", allow_pickle=True).item()

# Sadece İngilizce
en = embeddings["en"]  # (7, 384)

# Sadece İngilizce'ye PCA uygula
pca = PCA(n_components=3)
en_3d = pca.fit_transform(en)
print(f"Varyans: {pca.explained_variance_ratio_}")
print(f"Toplam: {pca.explained_variance_ratio_.sum():.3f}")

# Halkayı kapat
pts = np.vstack([en_3d, en_3d[0]])

fig = go.Figure()
fig.add_trace(go.Scatter3d(
    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
    mode='lines+markers+text',
    line=dict(color='cyan', width=6),
    marker=dict(size=8, color='cyan'),
    text=["Mon","Tue","Wed","Thu","Fri","Sat","Sun",""],
    textposition="top center",
    textfont=dict(size=12, color="white")
))

fig.update_layout(
    title="İngilizce — tek başına",
    template="plotly_dark",
    paper_bgcolor='black',
    scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode='data'
    )
)
fig.show()