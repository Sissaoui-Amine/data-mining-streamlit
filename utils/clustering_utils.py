from sklearn.cluster import KMeans, DBSCAN
import numpy as np

def run_kmeans(df, k):
    X = df.select_dtypes(include=np.number)
    model = KMeans(n_clusters=k)
    return model.fit_predict(X)

def run_dbscan(df):
    X = df.select_dtypes(include=np.number)
    model = DBSCAN()
    return model.fit_predict(X)

def run_diana(X, k):
    # tu copies EXACTEMENT ton code DIANA ici
    return labels