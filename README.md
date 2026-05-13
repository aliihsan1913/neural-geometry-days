# Neural Geometry of Time: Cross-Lingual Manifold Alignment 

This repository explores the latent geometric structures of temporal concepts across multiple languages using high-dimensional embedding spaces. Inspired by Goodfire AI's research, this study applies Procrustes Analysis to visualize and compare the structural fidelity of cyclical concepts (days of the week) in English, Turkish, German, and Italian.

##   Abstract

Recent advancements in AI interpretability suggest that Large Language Models (LLMs) encode certain concepts into specific geometric forms, such as circular manifolds for cyclical data. This project investigates whether this geometric "world model" is consistent across different languages. By projecting 19D embeddings into a 3D space and aligning them via Singular Value Decomposition (SVD), we observe significant variations in manifold resolution and structural stability across languages.

##   Methodology

The analysis follows a systematic pipeline to ensure comparative accuracy:

- **Feature Extraction:** Embeddings were extracted using the `multilingual-e5-small` model, focusing on the L2-normalized representations of temporal tokens.
- **Dimensionality Reduction:** PCA was utilized to project high-dimensional vectors into 3D space while maximizing preserved variance.
- **Geometric Alignment:** We employed Procrustes Superimposition (using SVD) to rotate non-English manifolds onto an English anchor, allowing for direct comparison of structural deviations.
- **Manifold Smoothing:** Quadratic splines were applied to the aligned nodes to visualize the continuous neural trajectory of the temporal cycle.

 **Limitations:** The 19D → 3D projection retains ~41% of variance, meaning some observed distortions may be projection artifacts rather than true geometric differences.

##   Key Observations & Hypotheses

The visualization (see `assets/`) reveals that while a general circular trend exists, geometric fidelity varies across languages:

1. **Language-Specific Distortion:** The English manifold exhibits high resolution and smoothness. In contrast, languages such as Turkish and German show jagged trajectories and node-specific deviations.
2. **Structural Anomalies:** Certain nodes demonstrate significant shifts from the universal loop. While polysemy (e.g., "Pazar" denoting both a day and a marketplace) is a potential factor, these shifts likely reflect broader training data imbalances and linguistic nuances in the model's internal representation.
3. **Projection Artifacts:** Some observed distortions may result from information loss during the 19D → 3D compression, highlighting the inherent complexity of cross-lingual interpretability research.

##   Repository Structure

├── scripts/
│   ├── embedding extraction.py   # Embedding retrieval and normalization
│   ├── procrutes.py              # Core Procrustes alignment algorithm
│   ├── procrutes extended.py     # "Exploded view" 3D comparative visualization
│   ├── PCA isomap.py             # Linear vs non-linear dimensionality reduction
│   └── halka.py                  # Cyclical geometry visualization
└── assets/
    └── embeddings.npy            # Stored L2-normalized vector data

##   References

- [Goodfire AI — Neural Geometry Research](https://www.goodfire.ai/research/the-world-inside-neural-networks)
- [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- Scipy: `scipy.linalg.svd`
- Sklearn: `sklearn.decomposition.PCA`