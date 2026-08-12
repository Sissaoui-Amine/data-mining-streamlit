"""
============================================================
  Mini Projet - Fouille de Données | Master 1 Bioinformatique
  Interface Streamlit - Pipeline complet de Data Mining
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
#  CONFIG GLOBALE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Data Mining App",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CSS PERSONNALISÉ
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* BACKGROUND GLOBAL */
.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: #e2e8f0;
}

/* TITRES */
h1, h2, h3 {
    font-weight: 700;
    letter-spacing: -0.5px;
}

/* GRAND TITRE */
.big-title {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 20px;
}

/* SECTIONS */
.section-title {
    font-size: 0.9rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 25px;
    margin-bottom: 8px;
}

/* CARTES */
.card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 20px;
    backdrop-filter: blur(10px);
    transition: 0.3s;
}

.card:hover {
    transform: translateY(-3px);
    border: 1px solid #38bdf8;
}

/* METRICS */
.metric-box {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 15px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
}

.metric-val {
    font-size: 1.8rem;
    font-weight: 700;
    color: #38bdf8;
}

.metric-label {
    font-size: 0.7rem;
    color: #94a3b8;
    text-transform: uppercase;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #020617;
    border-right: 1px solid #1e293b;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #6366f1, #38bdf8);
    border: none;
    border-radius: 8px;
    color: white;
    font-weight: 600;
    padding: 8px 16px;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #4f46e5, #0ea5e9);
}

/* INPUTS */
.stSelectbox label, .stSlider label {
    color: #94a3b8 !important;
}

/* TABLE */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 6px;
}
::-webkit-scrollbar-thumb {
    background: #38bdf8;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR - NAVIGATION
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 Data Mining")
    st.markdown("**Master 1 Bioinformatique**")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Accueil", "⚙️ Préprocessing", "🔵 Clustering", "🎯 Classification"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e'>Upload un fichier CSV<br>pour commencer.</small>",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────
#  STATE : stocker le dataframe préprocessé
# ─────────────────────────────────────────────
if "df_processed" not in st.session_state:
    st.session_state["df_processed"] = None
if "df_original" not in st.session_state:
    st.session_state["df_original"] = None


# ══════════════════════════════════════════════
#  PAGE : ACCUEIL
# ══════════════════════════════════════════════
if page == "🏠 Accueil":
    st.markdown('<div class="big-title">🧬 Pipeline de Fouille de Données</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="card">
            <div class="section-title">⚙️ Préprocessing</div>
            Upload CSV · Statistiques · Nettoyage · Normalisation · Visualisation
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
            <div class="section-title">🔵 Clustering</div>
            K-Means · K-Medoids · AGNES · DIANA · DBSCAN · Elbow · Silhouette · PCA 2D
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="card">
            <div class="section-title">🎯 Classification</div>
            Logistic Regression · Decision Tree · Accuracy · F1 · Confusion Matrix
        </div>""", unsafe_allow_html=True)

    st.info("👈 Utilise la barre latérale pour naviguer entre les sections.")


# ══════════════════════════════════════════════
#  PAGE : PRÉPROCESSING
# ══════════════════════════════════════════════
elif page == "⚙️ Préprocessing":
    st.markdown('<div class="big-title">⚙️ Préprocessing</div>', unsafe_allow_html=True)

    # — Upload —
    uploaded_file = st.file_uploader("📂 Charger un fichier CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state["df_original"] = df.copy()
        st.session_state["df_processed"] = df.copy()
        st.success(f"✅ Fichier chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    elif st.session_state["df_original"] is not None:
        df = st.session_state["df_processed"].copy()
        st.info("📋 Données précédemment chargées.")
    else:
        st.warning("⚠️ Veuillez uploader un fichier CSV pour continuer.")
        st.stop()

    # ── Aperçu ──────────────────────────────
    st.markdown('<div class="section-title">📋 Aperçu des données</div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Head", "Info", "Describe"])

    with tab1:
        n = st.slider("Nombre de lignes à afficher", 5, 50, 10)
        st.dataframe(df.head(n), use_container_width=True)

    with tab2:
        col_info = pd.DataFrame({
            "Colonne": df.columns,
            "Type": df.dtypes.values,
            "Non-nuls": df.notna().sum().values,
            "Nuls": df.isna().sum().values,
            "% Nuls": (df.isna().mean() * 100).round(2).values
        })
        st.dataframe(col_info, use_container_width=True)

    with tab3:
        st.dataframe(df.describe().T, use_container_width=True)

    # ── Valeurs manquantes ───────────────────
    st.markdown('<div class="section-title">🔍 Valeurs Manquantes</div>', unsafe_allow_html=True)
    missing = df.isna().sum()
    total_missing = missing.sum()

    if total_missing == 0:
        st.success("✅ Aucune valeur manquante détectée !")
    else:
        st.warning(f"⚠️ {total_missing} valeur(s) manquante(s) trouvée(s).")
        st.dataframe(missing[missing > 0].rename("Valeurs manquantes"), use_container_width=True)

        if st.button("🔧 Remplacer les valeurs manquantes par la moyenne"):
            numeric_cols = df.select_dtypes(include=np.number).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            st.session_state["df_processed"] = df.copy()
            st.success("✅ Valeurs manquantes remplacées par la moyenne !")
            st.rerun()

    # ── Normalisation ────────────────────────
    st.markdown('<div class="section-title">📐 Normalisation</div>', unsafe_allow_html=True)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if not numeric_cols:
        st.warning("Aucune colonne numérique disponible.")
    else:
        scaler_choice = st.selectbox("Choisir la méthode de normalisation", ["Aucune", "MinMaxScaler", "StandardScaler"])

        if scaler_choice != "Aucune" and st.button(f"✅ Appliquer {scaler_choice}"):
            scaler = MinMaxScaler() if scaler_choice == "MinMaxScaler" else StandardScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            st.session_state["df_processed"] = df.copy()
            st.success(f"✅ {scaler_choice} appliqué sur {len(numeric_cols)} colonnes numériques.")
            st.dataframe(df[numeric_cols].head(), use_container_width=True)

    # ── Visualisation ────────────────────────
    st.markdown('<div class="section-title">📊 Visualisation</div>', unsafe_allow_html=True)

    viz_type = st.selectbox("Type de visualisation", ["Boxplot", "Scatter Plot"])

    if viz_type == "Boxplot":
        col_box = st.selectbox("Colonne pour le boxplot", numeric_cols)
        fig, ax = plt.subplots(figsize=(6, 3))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        ax.boxplot(df[col_box].dropna(), patch_artist=True,
                   boxprops=dict(facecolor="#1f6feb", color="#58a6ff"),
                   medianprops=dict(color="#3fb950"),
                   whiskerprops=dict(color="#8b949e"),
                   capprops=dict(color="#8b949e"),
                   flierprops=dict(markerfacecolor="#f85149", marker="o"))
        ax.set_title(f"Boxplot — {col_box}", color="#e6edf3")
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        st.pyplot(fig)

    elif viz_type == "Scatter Plot":
        col_x = st.selectbox("Axe X", numeric_cols, index=0)
        col_y = st.selectbox("Axe Y", numeric_cols, index=min(1, len(numeric_cols)-1))
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        ax.scatter(df[col_x], df[col_y], alpha=0.6, color="#58a6ff", edgecolors="#1f6feb", linewidths=0.5, s=30)
        ax.set_xlabel(col_x, color="#8b949e")
        ax.set_ylabel(col_y, color="#8b949e")
        ax.set_title(f"Scatter : {col_x} vs {col_y}", color="#e6edf3")
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        st.pyplot(fig)


# ══════════════════════════════════════════════
#  PAGE : CLUSTERING
# ══════════════════════════════════════════════
elif page == "🔵 Clustering":
    st.markdown('<div class="big-title">🔵 Clustering</div>', unsafe_allow_html=True)

    if st.session_state["df_processed"] is None:
        st.warning("⚠️ Veuillez d'abord charger un fichier CSV dans la section Préprocessing.")
        st.stop()

    df = st.session_state["df_processed"].copy()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("❌ Pas assez de colonnes numériques pour le clustering.")
        st.stop()

    X = df[numeric_cols].dropna()

    # ── Paramètres ──────────────────────────
    st.markdown('<div class="section-title">⚙️ Paramètres</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        algo = st.selectbox("Algorithme", [
            "K-Means (sklearn)",
            "K-Medoids (manuel)",
            "AGNES — Agglomeratif (sklearn)",
            "DIANA — Divisif (manuel)",
            "DBSCAN (sklearn)"
        ])
    with col2:
        # DBSCAN n'utilise pas k
        if algo == "DBSCAN (sklearn)":
            eps_val   = st.slider("Epsilon (eps)", 0.1, 5.0, 0.5, step=0.05)
            min_s_val = st.slider("Min Samples", 2, 20, 5)
            k = 3  # valeur factice non utilisée
        else:
            k = st.slider("Nombre de clusters (k)", 2, 10, 3)

    # ── Courbe Elbow (K-Means uniquement) ────
    if algo in ["K-Means (sklearn)", "K-Medoids (manuel)"]:
        st.markdown('<div class="section-title">📉 Courbe Elbow (K-Means)</div>', unsafe_allow_html=True)
        inertias = []
        k_range = range(1, 11)
        for ki in k_range:
            km = KMeans(n_clusters=ki, random_state=42, n_init=10)
            km.fit(X)
            inertias.append(km.inertia_)

        fig, ax = plt.subplots(figsize=(7, 3))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        ax.plot(list(k_range), inertias, marker="o", color="#58a6ff", linewidth=2, markersize=7,
                markerfacecolor="#3fb950")
        ax.axvline(x=k, color="#f85149", linestyle="--", linewidth=1.5, label=f"k={k}")
        ax.set_xlabel("Nombre de clusters", color="#8b949e")
        ax.set_ylabel("Inertie", color="#8b949e")
        ax.set_title("Courbe Elbow", color="#e6edf3")
        ax.tick_params(colors="#8b949e")
        ax.legend(facecolor="#161b22", labelcolor="#e6edf3")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        st.pyplot(fig)

    # ── Dendrogramme (AGNES) ─────────────────
    if algo == "AGNES — Agglomeratif (sklearn)":
        linkage_method = st.selectbox("Méthode de linkage", ["ward", "complete", "average", "single"])
        st.markdown('<div class="section-title">🌿 Dendrogramme</div>', unsafe_allow_html=True)

        # Limiter à 200 points pour lisibilité
        X_sample = X.values[:200] if len(X) > 200 else X.values
        Z = linkage(X_sample, method=linkage_method)

        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        dendrogram(Z, ax=ax, color_threshold=0,
                   above_threshold_color="#58a6ff",
                   leaf_rotation=90, leaf_font_size=6,
                   link_color_func=lambda k: "#3fb950")
        ax.set_title(f"Dendrogramme — {linkage_method}", color="#e6edf3")
        ax.tick_params(colors="#8b949e")
        ax.set_ylabel("Distance", color="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        st.pyplot(fig)

    # ── Application de l'algorithme ──────────

    # Helper K-Medoids
    def k_medoids(X_arr, k, max_iter=100, random_state=42):
        """Implémentation manuelle de K-Medoids (PAM simplifié)."""
        rng = np.random.RandomState(random_state)
        n = len(X_arr)
        medoid_idx = rng.choice(n, k, replace=False)
        for _ in range(max_iter):
            dists = np.array([[np.linalg.norm(X_arr[i] - X_arr[m]) for m in medoid_idx]
                              for i in range(n)])
            assign = np.argmin(dists, axis=1)
            new_medoids = medoid_idx.copy()
            for c in range(k):
                cluster_pts = np.where(assign == c)[0]
                if len(cluster_pts) == 0:
                    continue
                best, best_cost = cluster_pts[0], np.inf
                for idx in cluster_pts:
                    cost = np.sum(np.linalg.norm(X_arr[cluster_pts] - X_arr[idx], axis=1))
                    if cost < best_cost:
                        best_cost, best = cost, idx
                new_medoids[c] = best
            if np.all(new_medoids == medoid_idx):
                break
            medoid_idx = new_medoids
        dists = np.array([[np.linalg.norm(X_arr[i] - X_arr[m]) for m in medoid_idx]
                          for i in range(n)])
        return np.argmin(dists, axis=1)

    # Helper DIANA (Divisive Analysis — manuel)
    def diana(X_arr, k):
        """
        Implémentation manuelle de DIANA (clustering hiérarchique divisif).
        Principe : partir d'un seul cluster, puis diviser récursivement
        le cluster au plus grand diamètre jusqu'à obtenir k clusters.
        """
        n = len(X_arr)
        clusters = [list(range(n))]   # Commence avec tous les points dans 1 cluster

        def diameter(idx_list):
            """Diamètre = distance max entre deux points du cluster."""
            if len(idx_list) < 2:
                return 0.0
            pts = X_arr[idx_list]
            max_d = 0.0
            for i in range(len(pts)):
                for j in range(i+1, len(pts)):
                    d = np.linalg.norm(pts[i] - pts[j])
                    if d > max_d:
                        max_d = d
            return max_d

        def split_cluster(idx_list):
            """
            Divise un cluster en 2 en isolant le point le plus éloigné
            des autres (algorithme de division de DIANA).
            """
            if len(idx_list) <= 1:
                return idx_list, []
            pts = X_arr[idx_list]
            # Trouver le point avec la plus grande distance moyenne aux autres
            avg_dists = np.array([
                np.mean(np.linalg.norm(pts - pts[i], axis=1))
                for i in range(len(pts))
            ])
            splinter_local = np.argmax(avg_dists)
            main_group   = [idx_list[i] for i in range(len(idx_list)) if i != splinter_local]
            split_group  = [idx_list[splinter_local]]

            # Itérer : déplacer dans split_group les points plus proches du splinter
            changed = True
            while changed:
                changed = False
                new_main = []
                for gi in main_group:
                    d_main   = np.mean(np.linalg.norm(X_arr[main_group] - X_arr[gi], axis=1)) if main_group else np.inf
                    d_split  = np.mean(np.linalg.norm(X_arr[split_group] - X_arr[gi], axis=1))
                    if d_split < d_main:
                        split_group.append(gi)
                        changed = True
                    else:
                        new_main.append(gi)
                main_group = new_main
            return main_group, split_group

        # Diviser jusqu'à obtenir k clusters
        while len(clusters) < k:
            # Choisir le cluster au plus grand diamètre
            diameters = [diameter(c) for c in clusters]
            idx_to_split = np.argmax(diameters)
            to_split = clusters.pop(idx_to_split)
            if len(to_split) < 2:
                clusters.append(to_split)
                break
            g1, g2 = split_cluster(to_split)
            if g1: clusters.append(g1)
            if g2: clusters.append(g2)

        # Construire le vecteur labels
        labels_out = np.zeros(n, dtype=int)
        for ci, cl in enumerate(clusters):
            for pt in cl:
                labels_out[pt] = ci
        return labels_out

    # ── Exécution ────────────────────────────
    if algo == "K-Means (sklearn)":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)

    elif algo == "K-Medoids (manuel)":
        with st.spinner("⏳ Calcul K-Medoids en cours..."):
            labels = k_medoids(X.values, k)

    elif algo == "AGNES — Agglomeratif (sklearn)":
        with st.spinner("⏳ Calcul AGNES en cours..."):
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
            labels = model.fit_predict(X)

    elif algo == "DIANA — Divisif (manuel)":
        with st.spinner("⏳ Calcul DIANA en cours... (peut prendre quelques secondes)"):
            labels = diana(X.values, k)

    elif algo == "DBSCAN (sklearn)":
        with st.spinner("⏳ Calcul DBSCAN en cours..."):
            model = DBSCAN(eps=eps_val, min_samples=min_s_val)
            labels = model.fit_predict(X)
        n_clusters_db = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise       = np.sum(labels == -1)
        st.info(f"🔍 DBSCAN — **{n_clusters_db}** cluster(s) trouvé(s) | **{n_noise}** point(s) bruit (-1)")

    # ── Score Silhouette ─────────────────────
    st.markdown('<div class="section-title">📊 Score de Silhouette</div>', unsafe_allow_html=True)

    unique_labels = set(labels)
    valid_labels  = unique_labels - {-1}   # exclure bruit DBSCAN

    if len(valid_labels) > 1:
        # Masquer les points bruit pour le calcul
        mask = labels != -1
        sil  = silhouette_score(X[mask], labels[mask]) if mask.sum() > 1 else 0.0
    else:
        sil = 0.0

    st.markdown(f"""
    <div class="metric-box" style="max-width:200px">
        <div class="metric-val">{sil:.4f}</div>
        <div class="metric-label">Silhouette Score</div>
    </div>""", unsafe_allow_html=True)

    if sil > 0.5:
        st.success("✅ Bon clustering (score > 0.5)")
    elif sil > 0.25:
        st.info("ℹ️ Clustering acceptable (0.25 < score ≤ 0.5)")
    else:
        st.warning("⚠️ Clustering faible ou non calculable (score ≤ 0.25)")

    # ── PCA 2D ───────────────────────────────
    st.markdown('<div class="section-title">🗺️ Projection PCA 2D</div>', unsafe_allow_html=True)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    all_lbls   = sorted(set(labels))
    n_colors   = max(len(all_lbls), 2)
    colors_map = plt.get_cmap("tab10", n_colors)

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")

    for ci, c in enumerate(all_lbls):
        idx = labels == c
        label_name = f"Bruit (noise)" if c == -1 else f"Cluster {c+1}"
        color      = "#8b949e" if c == -1 else colors_map(ci)
        marker     = "x"       if c == -1 else "o"
        ax.scatter(X_pca[idx, 0], X_pca[idx, 1],
                   label=label_name, alpha=0.7,
                   color=color, s=35, marker=marker, edgecolors="none")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", color="#8b949e")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", color="#8b949e")
    ax.set_title(f"Clusters — {algo}", color="#e6edf3")
    ax.tick_params(colors="#8b949e")
    ax.legend(facecolor="#161b22", labelcolor="#e6edf3", loc="best")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    st.pyplot(fig)


# ══════════════════════════════════════════════
#  PAGE : CLASSIFICATION
# ══════════════════════════════════════════════
elif page == "🎯 Classification":
    st.markdown(
        '<div class="big-title">🎯 Classification</div>',
        unsafe_allow_html=True
    )

    # Vérifier qu'un dataset est disponible
    if st.session_state["df_processed"] is None:
        st.warning(
            "⚠️ Veuillez d'abord charger un fichier CSV "
            "dans la section Préprocessing."
        )
        st.stop()

    # Récupérer le dataframe
    df = st.session_state["df_processed"].copy()

    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # ── Paramètres ─────────────────────────────

    st.markdown(
        '<div class="section-title">⚙️ Configuration</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        target_col = st.selectbox(
            "Colonne cible (target)",
            all_cols,
            index=len(all_cols) - 1
        )

    with col2:
        test_size = st.slider(
            "Taille du jeu de test (%)",
            10,
            40,
            20
        ) / 100

    col3, col4 = st.columns(2)

    with col3:
        model_choice = st.selectbox(
            "Modèle",
            [
                "Logistic Regression",
                "Decision Tree"
            ]
        )

    with col4:
        random_state = st.number_input(
            "Random State",
            value=42,
            step=1
        )

    # ── Préparation ─────────────────────────────

    feature_cols = [
        c for c in numeric_cols
        if c != target_col
    ]

    if not feature_cols:
        st.error(
            "❌ Pas assez de features numériques."
        )
        st.stop()

    # Garder uniquement les colonnes nécessaires
    df_clean = df[
        feature_cols + [target_col]
    ].dropna()

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    # Vérifier le nombre de classes
    if y.nunique() < 2:
        st.error(
            "❌ La colonne cible doit avoir au moins 2 classes."
        )
        st.stop()

    # Informations sur les données
    st.info(
        f"ℹ️ Features utilisées : "
        f"**{len(feature_cols)}** colonnes | "
        f"Cible : **{target_col}** "
        f"({y.nunique()} classes)"
    )

    # ── Classification ───────────────────────────

    if st.button("🚀 Lancer la Classification"):

        with st.spinner(
            "⏳ Entraînement en cours..."
        ):

            # ── Vérification des classes ──────────

            class_counts = y.value_counts()

            # Nombre de classes ayant au moins 2 exemples
            classes_valides = class_counts[
                class_counts >= 2
            ]

            # ── Split des données ─────────────────

            if class_counts.min() >= 2:

                # Stratification possible
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=int(random_state),
                    stratify=y
                )

            else:

                # Certaines classes n'ont qu'un seul exemple
                st.warning(
                    "⚠️ Certaines classes possèdent "
                    "moins de 2 exemples. "
                    "La stratification a été désactivée."
                )

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=int(random_state)
                )

            # Vérifier que le train contient au moins 2 classes
            if y_train.nunique() < 2:

                st.error(
                    "❌ Le jeu d'entraînement contient "
                    "moins de 2 classes. "
                    "Impossible d'entraîner le modèle."
                )

                st.stop()

            # ── Modèle ────────────────────────────

            if model_choice == "Logistic Regression":

                model = LogisticRegression(
                    max_iter=1000,
                    random_state=int(random_state)
                )

            else:

                model = DecisionTreeClassifier(
                    random_state=int(random_state)
                )

            # ── Entraînement ─────────────────────

            model.fit(
                X_train,
                y_train
            )

            # ── Prédiction ───────────────────────

            y_pred = model.predict(
                X_test
            )

        # ══════════════════════════════════════════
        #  MÉTRIQUES
        # ══════════════════════════════════════════

        st.markdown(
            '<div class="section-title">'
            '📊 Métriques d\'Évaluation'
            '</div>',
            unsafe_allow_html=True
        )

        # Type de moyenne
        avg = (
            "binary"
            if y.nunique() == 2
            else "weighted"
        )

        # Accuracy
        acc = accuracy_score(
            y_test,
            y_pred
        )

        # Precision
        prec = precision_score(
            y_test,
            y_pred,
            average=avg,
            zero_division=0
        )

        # Recall
        rec = recall_score(
            y_test,
            y_pred,
            average=avg,
            zero_division=0
        )

        # F1
        f1 = f1_score(
            y_test,
            y_pred,
            average=avg,
            zero_division=0
        )

        # ── Affichage des métriques ──────────────

        m1, m2, m3, m4 = st.columns(4)

        metrics = [
            ("Accuracy", acc),
            ("Precision", prec),
            ("Recall", rec),
            ("F1-Score", f1)
        ]

        for col, (name, val) in zip(
            [m1, m2, m3, m4],
            metrics
        ):

            with col:

                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-val">
                            {val:.3f}
                        </div>
                        <div class="metric-label">
                            {name}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # ══════════════════════════════════════════
        #  MATRICE DE CONFUSION
        # ══════════════════════════════════════════

        st.markdown(
            '<div class="section-title">'
            '🟥 Matrice de Confusion'
            '</div>',
            unsafe_allow_html=True
        )

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        labels_unique = sorted(
            y.unique()
        )

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        fig.patch.set_facecolor(
            "#161b22"
        )

        ax.set_facecolor(
            "#0d1117"
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels_unique,
            yticklabels=labels_unique,
            ax=ax,
            linewidths=0.5,
            linecolor="#30363d",
            annot_kws={
                "color": "#e6edf3",
                "fontsize": 12
            }
        )

        ax.set_xlabel(
            "Prédit",
            color="#8b949e",
            labelpad=10
        )

        ax.set_ylabel(
            "Réel",
            color="#8b949e",
            labelpad=10
        )

        ax.set_title(
            f"Matrice de Confusion — {model_choice}",
            color="#e6edf3",
            pad=12
        )

        ax.tick_params(
            colors="#8b949e"
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.yticks(
            rotation=0
        )

        st.pyplot(fig)

        # ══════════════════════════════════════════
        #  RÉSUMÉ
        # ══════════════════════════════════════════

        st.markdown(
            '<div class="section-title">'
            '📋 Résumé'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="card">
                <b>Modèle :</b> {model_choice}<br>
                <b>Train :</b> {len(X_train)} exemples |
                <b>Test :</b> {len(X_test)} exemples<br>
                <b>Classes :</b> {list(labels_unique)}<br>
                <b>Features :</b>
                {', '.join(feature_cols[:5])}
                {'...' if len(feature_cols) > 5 else ''}
            </div>
            """,
            unsafe_allow_html=True
        )

        # ── Message selon Accuracy ───────────────

        if acc >= 0.85:

            st.success(
                f"🎉 Excellent ! Accuracy = {acc:.2%}"
            )

        elif acc >= 0.70:

            st.info(
                f"✅ Bon modèle. Accuracy = {acc:.2%}"
            )

        else:

            st.warning(
                f"⚠️ Modèle à améliorer. "
                f"Accuracy = {acc:.2%}"
            )