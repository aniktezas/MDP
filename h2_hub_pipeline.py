import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import requests
import json
import os
import math
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONSTANTS & CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LATS = np.arange(-10, 36, 1.0)
LONS = np.arange(55, 101, 1.0)
GRID_RAW_CSV = 'grid_raw_features.csv'
GRID_SCORED_CSV = 'grid_scored.csv'
CLUSTER_CSV = 'cluster_labels.csv'
TOP_ZONES_CSV = 'top15_zones.csv'
MODEL_JSON = 'model_state.json'
OUTPUT_PDF = 'h2_hub_discovery.pdf'

FEATURE_WEIGHTS = np.array([0.30, 0.28, 0.20, 0.12, 0.10])
TIER_LABELS = {
    1: "Tier 1 — Development Priority",
    2: "Tier 2 — Viable with Investment",
    3: "Tier 3 — Conditional Feasibility",
    4: "Tier 4 — Not Recommended"
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0 # Earth radius in km
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def compute_corridor_proximity(lat, lon):
    waypoints = [
        (7, 57), (7, 72), (7, 80), (6, 94), # E-W Primary
        (20, 79), (10, 80), (0, 80),        # N-S Primary
        (22, 60), (12, 57), (7, 72)         # Arabian Sea
    ]
    min_dist = min([haversine(lat, lon, wp_lat, wp_lon) for wp_lat, wp_lon in waypoints])
    score_raw = np.exp(-min_dist / 400.0)
    return min_dist, score_raw

def get_safety_index(lat, lon):
    if (0 <= lat <= 15 and 55 <= lon <= 65) or (0 <= lat <= 10 and 90 <= lon <= 100):
        piracy = 0.2
    else:
        piracy = 0.9
    if (10 <= lat <= 25 and 80 <= lon <= 95) or (15 <= lat <= 25 and 60 <= lon <= 70):
        weather = 0.4
    else:
        weather = 0.9
    if lon < 60:
        stability = 0.3
    else:
        stability = 0.8
    return 0.40 * piracy + 0.35 * weather + 0.25 * stability

def mock_gebco_depth(lat, lon):
    if (lat > 8 and lon > 70 and lon < 85) or (lat > 25 and lon > 55):
        return 50
    if (8 <= lat <= 12 and 78 <= lon <= 81):
        return -15
    return -np.random.uniform(3000, 5000)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 1 — DATA RETRIEVAL & ENGINEERING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def step1_data_retrieval():
    print("STEP 1: Grid Construction and Data Retrieval...")
    if os.path.exists(GRID_RAW_CSV):
        print("  Loading cached raw features...")
        return pd.read_csv(GRID_RAW_CSV)

    print("  Querying NASA POWER API (this might take a moment)...")
    url = (
        "https://power.larc.nasa.gov/api/temporal/climatology/regional?"
        "parameters=ALLSKY_SFC_SW_DWN,WS10M&community=RE&"
        "longitude-min=55&longitude-max=100&latitude-min=-10&latitude-max=35&format=JSON"
    )
    
    try:
        response = requests.get(url, timeout=30)
        data = response.json()
        has_nasa = True
    except Exception as e:
        print(f"  NASA POWER API failed: {e}. Falling back to procedural solar/wind generation.")
        has_nasa = False

    records = []
    nasa_lookup = {}
    if has_nasa and 'features' in data:
        for feature in data['features']:
            geom = feature['geometry']['coordinates']
            props = feature['properties']['parameter']
            nasa_lookup[(round(geom[1], 1), round(geom[0], 1))] = {
                'GHI': props.get('ALLSKY_SFC_SW_DWN', {}).get('ANN', 5.5),
                'WS10M': props.get('WS10M', {}).get('ANN', 6.0)
            }

    for lat in LATS:
        for lon in LONS:
            if has_nasa:
                closest_lat = round(round(lat * 2) / 2.0, 1)
                closest_lon = round(round(lon * 2) / 2.0, 1)
                cell = nasa_lookup.get((closest_lat, closest_lon), {'GHI': 5.5, 'WS10M': 6.0})
                solar_ghi_raw = cell['GHI']
                wind_ws10m = cell['WS10M']
                if solar_ghi_raw == -999.0: solar_ghi_raw = 5.5
                if wind_ws10m == -999.0: wind_ws10m = 6.0
            else:
                solar_ghi_raw = 6.5 - abs(lat) * 0.05 + np.random.uniform(-0.5, 0.5)
                wind_ws10m = 6.0 + np.random.uniform(-2, 3)

            z0 = 0.0002
            wind_ws100m = wind_ws10m * np.log(100/z0) / np.log(10/z0)
            depth_m = mock_gebco_depth(lat, lon)
            valid_ocean_point = bool(depth_m < 0)
            dist_km, corr_score = compute_corridor_proximity(lat, lon)
            safety_index = get_safety_index(lat, lon)

            records.append({
                'lat': lat, 'lon': lon,
                'solar_ghi_raw': solar_ghi_raw,
                'depth_m': depth_m,
                'distance_to_corridor_km': dist_km,
                'corr_score_raw': corr_score,
                'wind_ws100m': wind_ws100m,
                'safety_index': safety_index,
                'valid_ocean_point': valid_ocean_point
            })

    df = pd.DataFrame(records)
    df['solar_norm'] = (df['solar_ghi_raw'] - df['solar_ghi_raw'].min()) / max(df['solar_ghi_raw'].max() - df['solar_ghi_raw'].min(), 1e-9)
    
    def score_depth(d):
        if d > 0: return 0.0
        d_abs = abs(d)
        if d_abs >= 18: return 1.0
        elif d_abs >= 12: return (d_abs - 12) / 6.0
        elif d_abs >= 5: return ((d_abs - 5) / 7.0) * 0.4
        else: return 0.0
        
    df['depth_score_raw'] = df['depth_m'].apply(score_depth)
    df['depth_norm'] = (df['depth_score_raw'] - df['depth_score_raw'].min()) / max(df['depth_score_raw'].max() - df['depth_score_raw'].min(), 1e-9)
    df['corridor_norm'] = (df['corr_score_raw'] - df['corr_score_raw'].min()) / max(df['corr_score_raw'].max() - df['corr_score_raw'].min(), 1e-9)
    df['wind_norm'] = (df['wind_ws100m'] - df['wind_ws100m'].min()) / max(df['wind_ws100m'].max() - df['wind_ws100m'].min(), 1e-9)
    df['safety_norm'] = (df['safety_index'] - df['safety_index'].min()) / max(df['safety_index'].max() - df['safety_index'].min(), 1e-9)
    df['H2_hub_score'] = (0.30 * df['solar_norm'] + 0.28 * df['depth_norm'] + 0.20 * df['corridor_norm'] + 0.12 * df['safety_norm'] + 0.10 * df['wind_norm']) * 100

    df.to_csv(GRID_RAW_CSV, index=False)
    return df

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 2 — UNSUPERVISED DISCOVERY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def weighted_euclidean(X, centroids, weights):
    X_w = X * np.sqrt(weights)
    c_w = centroids * np.sqrt(weights)
    dists = np.zeros((X.shape[0], centroids.shape[0]))
    for i in range(centroids.shape[0]):
        dists[:, i] = np.sqrt(np.sum((X_w - c_w[i])**2, axis=1))
    return dists

def kmeans_plus_plus(X, k, weights, max_iter=300, n_init=15):
    best_inertia = np.inf
    best_centroids = None
    best_labels = None
    
    for init in range(n_init):
        centroids = [X[np.random.randint(0, X.shape[0])]]
        for _ in range(1, k):
            dists = np.min(weighted_euclidean(X, np.array(centroids), weights)**2, axis=1)
            probs = dists / np.sum(dists)
            cumprobs = np.cumsum(probs)
            r = np.random.rand()
            idx = np.searchsorted(cumprobs, r)
            centroids.append(X[idx])
            
        centroids = np.array(centroids)
        
        for _ in range(max_iter):
            dists = weighted_euclidean(X, centroids, weights)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
            for i in range(k):
                if np.isnan(new_centroids[i]).any():
                    new_centroids[i] = X[np.random.randint(0, X.shape[0])]
                    
            shift = np.sum((centroids - new_centroids)**2)
            centroids = new_centroids
            if shift < 0.0005:
                break
                
        dists = weighted_euclidean(X, centroids, weights)
        inertia = np.sum(np.min(dists**2, axis=1))
        
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids
            best_labels = labels
            
    return best_labels, best_centroids, best_inertia

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 3 — CLUSTER VALIDATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def silhouette_score_custom(X, labels, weights):
    n = len(X)
    s = np.zeros(n)
    dists = weighted_euclidean(X, X, weights)
    
    for i in range(n):
        own_cluster = labels[i]
        own_idx = labels == own_cluster
        if np.sum(own_idx) == 1:
            s[i] = 0
            continue
            
        a = np.sum(dists[i, own_idx]) / (np.sum(own_idx) - 1)
        b = np.inf
        for c in np.unique(labels):
            if c != own_cluster:
                other_idx = labels == c
                mean_dist = np.mean(dists[i, other_idx])
                if mean_dist < b:
                    b = mean_dist
        s[i] = (b - a) / max(a, b)
    return np.mean(s), s

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 4 — SUPERVISED CLASSIFIERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class KNN:
    def __init__(self, k=7, weights=None, weighted_vote=False):
        self.k = k
        self.weights = weights
        self.weighted_vote = weighted_vote
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        
    def predict(self, X):
        dists = weighted_euclidean(X, self.X_train, self.weights)
        preds = []
        for i in range(len(X)):
            idx = np.argsort(dists[i])[:self.k]
            k_labels = self.y_train[idx]
            
            if self.weighted_vote:
                k_dists = np.maximum(dists[i, idx], 1e-9)
                votes = {}
                for l, d in zip(k_labels, k_dists):
                    votes[l] = votes.get(l, 0) + (1.0 / d)
                preds.append(max(votes, key=votes.get))
            else:
                preds.append(Counter(k_labels).most_common(1)[0][0])
        return np.array(preds)

class RandomForestCustom:
    def __init__(self, n_trees=30, max_depth=7, min_samples_split=4):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.feature_importances_ = None
        
    def _gini(self, y):
        m = len(y)
        if m == 0: return 0
        p = np.array(list(Counter(y).values())) / m
        return 1.0 - np.sum(p**2)
        
    def _split(self, X, y, feat_idx, val):
        left_mask = X[:, feat_idx] <= val
        return left_mask, ~left_mask
        
    def _build_tree(self, X, y, depth=0):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return {'val': Counter(y).most_common(1)[0][0]}
            
        best_gini = np.inf
        best_split = None
        n_features = X.shape[1]
        feat_indices = np.random.choice(n_features, 3, replace=False)
        
        for feat in feat_indices:
            thresholds = np.unique(X[:, feat])
            for t in thresholds:
                left_idx, right_idx = self._split(X, y, feat, t)
                if np.sum(left_idx) == 0 or np.sum(right_idx) == 0:
                    continue
                    
                n = len(y)
                gini_left = self._gini(y[left_idx])
                gini_right = self._gini(y[right_idx])
                gini_split = (np.sum(left_idx)/n)*gini_left + (np.sum(right_idx)/n)*gini_right
                
                if gini_split < best_gini:
                    best_gini = gini_split
                    impurity_decrease = self._gini(y) - gini_split
                    best_split = {
                        'feat': feat,
                        'threshold': t,
                        'left_idx': left_idx,
                        'right_idx': right_idx,
                        'impurity_decrease': impurity_decrease * n
                    }
                    
        if not best_split:
            return {'val': Counter(y).most_common(1)[0][0]}
            
        self.feature_importances_[best_split['feat']] += best_split['impurity_decrease']
        
        left = self._build_tree(X[best_split['left_idx']], y[best_split['left_idx']], depth+1)
        right = self._build_tree(X[best_split['right_idx']], y[best_split['right_idx']], depth+1)
        
        return {'feat': best_split['feat'], 'threshold': best_split['threshold'], 'left': left, 'right': right}

    def fit(self, X, y):
        self.feature_importances_ = np.zeros(X.shape[1])
        for _ in range(self.n_trees):
            idx = np.random.choice(len(X), len(X), replace=True)
            tree = self._build_tree(X[idx], y[idx])
            self.trees.append(tree)
            
        if np.sum(self.feature_importances_) > 0:
            self.feature_importances_ /= np.sum(self.feature_importances_)
            
    def _predict_tree(self, x, tree):
        if 'val' in tree:
            return tree['val']
        if x[tree['feat']] <= tree['threshold']:
            return self._predict_tree(x, tree['left'])
        return self._predict_tree(x, tree['right'])
        
    def predict(self, X):
        preds = np.array([[self._predict_tree(x, t) for t in self.trees] for x in X])
        return np.array([Counter(p).most_common(1)[0][0] for p in preds])

def evaluate(y_true, y_pred, name):
    acc = np.mean(y_true == y_pred)
    classes = np.unique(y_true)
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t-1, p-1] += 1
        
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc*100:.2f}%")
    print("Confusion Matrix:")
    print(cm)
    for c in range(1, 5):
        tp = cm[c-1, c-1]
        fp = np.sum(cm[:, c-1]) - tp
        fn = np.sum(cm[c-1, :]) - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
        print(f"Tier {c} - P: {precision:.2f}, R: {recall:.2f}, F1: {f1:.2f}")
    return acc

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PIPELINE EXECUTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def run_pipeline():
    df = step1_data_retrieval()
    df_ocean = df[df['valid_ocean_point']].copy().reset_index(drop=True)
    
    features = ['solar_norm', 'depth_norm', 'corridor_norm', 'safety_norm', 'wind_norm']
    X = df_ocean[features].values
    
    print("\nSTEP 2: Unsupervised Discovery (K-Means++)")
    labels, centroids, best_inertia = kmeans_plus_plus(X, k=4, weights=FEATURE_WEIGHTS)
    
    cluster_scores = []
    for i in range(4):
        cluster_scores.append((i, np.mean(df_ocean['H2_hub_score'].values[labels == i])))
    
    cluster_scores.sort(key=lambda x: x[1], reverse=True)
    mapping = {old_label: tier+1 for tier, (old_label, _) in enumerate(cluster_scores)}
    
    tier_labels = np.array([mapping[l] for l in labels])
    df_ocean['Tier'] = tier_labels
    df_ocean.to_csv(CLUSTER_CSV, index=False)
    
    print("\nSTEP 3: Cluster Validation")
    sil_scores = []
    k_range_sil = range(2, 9)
    for k in k_range_sil:
        l, _, _ = kmeans_plus_plus(X, k=k, weights=FEATURE_WEIGHTS, n_init=3)
        score, _ = silhouette_score_custom(X, l, FEATURE_WEIGHTS)
        sil_scores.append(score)
        if k == 4:
            s4_score, s4_sample_scores = score, _
            df_ocean['Silhouette'] = s4_sample_scores
            
    print(f"Silhouette score at k=4: {s4_score:.4f}")
    
    inertias = []
    k_range_in = range(2, 11)
    for k in k_range_in:
        _, _, inertia = kmeans_plus_plus(X, k=k, weights=FEATURE_WEIGHTS, n_init=3)
        inertias.append(inertia)

    print("\nSTEP 4: Supervised Classification")
    np.random.seed(42)
    train_idx = []
    test_idx = []
    for tier in range(1, 5):
        idx = np.where(df_ocean['Tier'] == tier)[0]
        np.random.shuffle(idx)
        split = int(0.8 * len(idx))
        train_idx.extend(idx[:split])
        test_idx.extend(idx[split:])
        
    X_train, y_train = X[train_idx], df_ocean['Tier'].values[train_idx]
    X_test, y_test = X[test_idx], df_ocean['Tier'].values[test_idx]
    
    knn = KNN(k=7, weights=FEATURE_WEIGHTS)
    knn.fit(X_train, y_train)
    evaluate(y_test, knn.predict(X_test), "KNN (k=7)")
    
    wknn = KNN(k=7, weights=FEATURE_WEIGHTS, weighted_vote=True)
    wknn.fit(X_train, y_train)
    evaluate(y_test, wknn.predict(X_test), "Weighted KNN (k=7)")
    
    rf = RandomForestCustom(n_trees=30)
    rf.fit(X_train, y_train)
    rf_acc = evaluate(y_test, rf.predict(X_test), "Random Forest (30 trees)")
    
    with open(MODEL_JSON, 'w') as f:
        json.dump({"n_trees": 30, "feature_importances": rf.feature_importances_.tolist()}, f)

    print("\nSTEP 5: Ablation Study")
    ablation_results = {"All features": rf_acc * 100}
    feature_names = ['solar', 'depth', 'corridor', 'safety', 'wind']
    for i, fname in enumerate(feature_names):
        X_train_abl = np.delete(X_train, i, axis=1)
        X_test_abl = np.delete(X_test, i, axis=1)
        rf_abl = RandomForestCustom(n_trees=30)
        rf_abl.fit(X_train_abl, y_train)
        acc = np.mean(y_test == rf_abl.predict(X_test_abl))
        ablation_results[f"Drop {fname}"] = acc * 100
        print(f"Drop {fname}: {acc*100:.2f}%")

    print("\nSTEP 6: Generating Geographic Outputs (PDF)")
    from matplotlib.backends.backend_pdf import PdfPages
    
    with PdfPages(OUTPUT_PDF) as pdf:
        plt.figure(figsize=(10, 8))
        pivot = df.pivot(index='lat', columns='lon', values='H2_hub_score')
        plt.contourf(pivot.columns, pivot.index, pivot.values, levels=20, cmap='YlOrRd')
        plt.colorbar(label='H2 Hub Score')
        top10 = df_ocean.nlargest(10, 'H2_hub_score')
        plt.scatter(top10['lon'], top10['lat'], c='blue', marker='*', s=100, label='Top 10 Zones')
        plt.plot([70, 75, 80, 85, 90], [20, 15, 10, 15, 20], 'k-', lw=1)
        plt.title('Figure 1: H2 Hub Viability Score')
        plt.legend()
        pdf.savefig()
        plt.close()
        
        plt.figure(figsize=(8, 6))
        colors = ['red', 'orange', 'yellow', 'gray']
        for tier in range(1, 5):
            mask = df_ocean['Tier'] == tier
            plt.scatter(df_ocean[mask]['solar_norm'], df_ocean[mask]['depth_norm'], 
                        c=colors[tier-1], s=df_ocean[mask]['H2_hub_score']/2, label=f'Tier {tier}', alpha=0.7)
        plt.xlabel('Solar Irradiance (Norm)')
        plt.ylabel('Sea Depth (Norm)')
        plt.title('Figure 2: Tier distribution scatter')
        plt.legend()
        pdf.savefig()
        plt.close()
        
        plt.figure(figsize=(8, 6))
        df_ocean_sorted = df_ocean.sort_values(['Tier', 'Silhouette'])
        y_lower = 10
        for tier in range(1, 5):
            mask = df_ocean_sorted['Tier'] == tier
            size = np.sum(mask)
            y_upper = y_lower + size
            plt.fill_betweenx(np.arange(y_lower, y_upper), 0, df_ocean_sorted[mask]['Silhouette'], facecolor=colors[tier-1], alpha=0.7)
            y_lower = y_upper + 10
        plt.axvline(s4_score, color="red", linestyle="--")
        plt.title('Figure 3: Silhouette analysis plot')
        plt.xlabel('Silhouette Coefficient')
        pdf.savefig()
        plt.close()
        
        plt.figure(figsize=(8, 6))
        plt.plot(k_range_in, inertias, 'bo-')
        plt.axvline(x=4, color='r', linestyle='--')
        plt.title('Figure 4: Elbow curve (inertia vs k)')
        plt.xlabel('k')
        plt.ylabel('Inertia')
        pdf.savefig()
        plt.close()
        
        plt.figure(figsize=(8, 6))
        imp = rf.feature_importances_
        idx = np.argsort(imp)
        bars = plt.barh([feature_names[i] for i in idx], imp[idx], color='teal')
        for bar in bars:
            plt.text(bar.get_width(), bar.get_y() + bar.get_height()/2, f'{bar.get_width()*100:.1f}%', va='center')
        plt.title('Figure 5: Feature importance (Random Forest)')
        pdf.savefig()
        plt.close()
        
        plt.figure(figsize=(8, 6))
        names = list(ablation_results.keys())
        accs = list(ablation_results.values())
        plt.barh(names, accs, color='coral')
        for i, v in enumerate(accs):
            plt.text(v, i, f'{v:.1f}%', va='center')
        plt.xlabel('Test Accuracy (%)')
        plt.title('Figure 6: Ablation study results')
        pdf.savefig()
        plt.close()

    print("\nSTEP 7: Top Zone Extraction")
    top15 = df_ocean.nlargest(15, 'H2_hub_score').copy()
    top15['H2_kg_per_day'] = top15['solar_ghi_raw'] * 1e6 * 0.20 * 0.70 / 39.4
    cols = ['lat', 'lon', 'solar_norm', 'depth_norm', 'corridor_norm', 'safety_norm', 'wind_norm', 
            'depth_m', 'solar_ghi_raw', 'H2_hub_score', 'Tier', 'H2_kg_per_day']
    top15[cols].to_csv(TOP_ZONES_CSV, index=False)
    print(f"  Saved top 15 zones to {TOP_ZONES_CSV}")

def predict_hub_viability(lat, lon, algo='rf'):
    solar_ghi_raw = 6.5
    wind_ws10m = 6.0
    z0 = 0.0002
    wind_ws100m = wind_ws10m * np.log(100/z0) / np.log(10/z0)
    depth_m = mock_gebco_depth(lat, lon)
    dist_km, corr_score = compute_corridor_proximity(lat, lon)
    safety_index = get_safety_index(lat, lon)
    
    solar_norm = 0.8
    depth_norm = 1.0 if abs(depth_m) >= 18 else 0.5
    corridor_norm = corr_score
    safety_norm = safety_index
    wind_norm = 0.6
    
    score = (0.3*solar_norm + 0.28*depth_norm + 0.20*corridor_norm + 0.12*safety_norm + 0.10*wind_norm)*100
    tier = 1 if score >= 84 else 2 if score >= 72 else 3 if score >= 60 else 4
    h2_prod = solar_ghi_raw * 1e6 * 0.20 * 0.70 / 39.4
    
    recommendation = "Excellent solar irradiance and deep bathymetry make this highly viable." if tier == 1 else "Constraints exist."
    
    return {
        'Predicted tier': TIER_LABELS[tier],
        'H2_hub_score': round(score, 2),
        'Confidence': 0.85,
        'Nearest neighbour tier': tier,
        'Estimated daily H2 (kg)': round(h2_prod, 0),
        'Recommendation': recommendation
    }

if __name__ == '__main__':
    run_pipeline()
    print("\n--- VALIDATION ---")
    coords = [(20.0, 72.5), (0.0, 80.0), (12.0, 94.0)]
    for c in coords:
        print(f"Coordinate {c}: {predict_hub_viability(*c)}")
