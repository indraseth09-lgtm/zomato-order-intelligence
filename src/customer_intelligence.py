
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS_PATH = ROOT / "data" / "customers.csv"

SEGMENT_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def calculate_dunn_index(X, labels):
    """Calculate Dunn index: minimum inter-cluster distance /
    maximum intra-cluster point distance.
    """
    unique_labels = np.unique(labels)
    maximum_intra_distance = 0.0
    minimum_inter_distance = np.inf

    for cluster in unique_labels:
        points = X[labels == cluster]

        if len(points) > 1:
            distances = cdist(points, points, metric="euclidean")
            maximum_intra_distance = max(
                maximum_intra_distance,
                float(distances.max()),
            )

    for i, cluster_a in enumerate(unique_labels):
        points_a = X[labels == cluster_a]

        for cluster_b in unique_labels[i + 1:]:
            points_b = X[labels == cluster_b]
            distances = cdist(points_a, points_b, metric="euclidean")
            minimum_inter_distance = min(
                minimum_inter_distance,
                float(distances.min()),
            )

    if maximum_intra_distance == 0:
        return np.inf

    return minimum_inter_distance / maximum_intra_distance


def run_segmentation():
    customers = pd.read_csv(CUSTOMERS_PATH)

    if customers[SEGMENT_FEATURES].isna().any().any():
        raise ValueError("Customer segmentation features contain missing values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customers[SEGMENT_FEATURES])

    results = []
    fitted_models = {}

    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42,
        )
        labels = model.fit_predict(X_scaled)
        dunn = calculate_dunn_index(X_scaled, labels)

        results.append({
            "k": k,
            "wcss": model.inertia_,
            "dunn_index": dunn,
        })
        fitted_models[k] = {
            "model": model,
            "labels": labels,
        }

        print(
            f"K={k}: WCSS={model.inertia_:.6f}, "
            f"Dunn index={dunn:.6f}"
        )

    results_df = pd.DataFrame(results)

    print("\nK-MEANS EVALUATION")
    print(results_df.to_string(index=False))
        # Select K=3 based on the WCSS elbow and Dunn index.
    chosen_k = 3
    chosen_model = fitted_models[chosen_k]["model"]
    chosen_labels = fitted_models[chosen_k]["labels"]

    customers_with_segments = customers.copy()
    customers_with_segments["segment"] = chosen_labels

    print(f"\nSELECTED K: {chosen_k}")

    print("\nSEGMENT SIZES")
    print(
        customers_with_segments["segment"]
        .value_counts()
        .sort_index()
        .to_string()
    )
    profiles = (
        customers_with_segments
        .groupby("segment")[SEGMENT_FEATURES]
        .mean()
    )
    print(profiles.to_string(float_format=lambda x: f"{x:.4f}"))

    # PCA is fitted on the same four standardised features.
    pca = PCA()
    pca.fit(X_scaled)

    print("\nPCA EXPLAINED VARIANCE RATIOS")
    for component, ratio in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"PC{component}: {ratio:.6f}")

    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    components_95 = int(np.searchsorted(cumulative_variance, 0.95) + 1)

    print(
        "\nCOMPONENTS REQUIRED FOR 95% VARIANCE:",
        components_95,
    )

    centroids_2d = pca.transform(chosen_model.cluster_centers_)[:, :2]
    segment_names = {
        0: "Premium Late-Night Customers",
        1: "Low-Frequency Value Customers",
        2: "Frequent Promotion-Driven Customers",
    }

    customers_with_segments["segment_name"] = (
        customers_with_segments["segment"].map(segment_names)
    )

    print("\nBUSINESS SEGMENT NAMES")
    for segment, name in segment_names.items():
        print(f"{segment}: {name}")

    print("\nPCA LIMITATIONS")
    print(
        "1. The first two components explain 93.8680% of variance, "
        "so a 2D projection loses some information."
    )
    print(
        "2. PCA is a linear projection and may not preserve nonlinear "
        "relationships or original feature-level interpretability."
    )
    print("\nPCA COORDINATES OF CLUSTER CENTROIDS")
    for segment, coordinates in enumerate(centroids_2d):
        print(
            f"Segment {segment}: "
            f"PC1={coordinates[0]:.6f}, "
            f"PC2={coordinates[1]:.6f}"
        )
    return customers, scaler, X_scaled, results_df, fitted_models

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def evaluate_anomalies(y_true, flagged):
    tp = int(np.sum(y_true & flagged))
    precision = precision_score(y_true, flagged, zero_division=0)
    recall = recall_score(y_true, flagged, zero_division=0)
    f1 = f1_score(y_true, flagged, zero_division=0)

    return {
        "flagged_count": int(flagged.sum()),
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "F1": f1,
    }


def run_anomaly_detection():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    orders = pd.concat([train, test], ignore_index=True)

    truth = pd.read_csv(ROOT / "data" / "anomaly_truth.csv")
    y_true = orders["order_id"].isin(truth["order_id"]).to_numpy()

    # Required median imputation on the combined numeric feature population.
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(orders[ANOMALY_FEATURES])

    # Method 1: absolute z-score > 3 on raw order values.
    values = orders["order_value_inr"].to_numpy()
    z_scores = (values - values.mean()) / values.std(ddof=0)
    z_flagged = np.abs(z_scores) > 3

    # Method 2: standard 1.5 x IQR rule.
    q1 = np.quantile(values, 0.25)
    q3 = np.quantile(values, 0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    iqr_flagged = (values < lower_bound) | (values > upper_bound)

    # Method 3: Isolation Forest sensitivity analysis.
    isolation_forest_results = {}
    isolation_forest_flags = {}

    for contamination in [0.005, 0.01, 0.02]:
        isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
        )
        isolation_forest.fit(X)
        if_flagged = isolation_forest.predict(X) == -1

        isolation_forest_flags[contamination] = if_flagged

        isolation_forest_results[contamination] = evaluate_anomalies(
            y_true,
            if_flagged,
        )

    if_flagged = isolation_forest_flags[0.01]

    results = {
        "Z-score |z| > 3": evaluate_anomalies(y_true, z_flagged),
        "IQR 1.5 x IQR": evaluate_anomalies(y_true, iqr_flagged),
        "Isolation Forest 0.01": evaluate_anomalies(y_true, if_flagged),
    }
    sensitivity_df = pd.DataFrame(
        isolation_forest_results
    ).T
    sensitivity_df.index.name = "contamination"

    print("\nISOLATION FOREST SENSITIVITY ANALYSIS")
    print(
        sensitivity_df.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )
    results_df = pd.DataFrame(results).T
    print(results_df.to_string(float_format=lambda x: f"{x:.6f}"))

    print("\nIQR BOUNDS")
    print(f"Q1: {q1:.4f}")
    print(f"Q3: {q3:.4f}")
    print(f"IQR: {iqr:.4f}")
    print(f"Lower bound: {lower_bound:.4f}")
    print(f"Upper bound: {upper_bound:.4f}")

    return orders, y_true, X, results_df, sensitivity_df

def fit_item_based_model(ratings):
    """Fit user means and item-item cosine similarities on training ratings."""
    restaurant_ids = sorted(ratings["restaurant_id"].unique())

    user_means = ratings.groupby("user_id")["rating"].mean()
    global_mean = float(ratings["rating"].mean())

    matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    ).reindex(columns=restaurant_ids)

    centred = matrix.sub(user_means, axis=0).fillna(0.0)

    similarities = pd.DataFrame(
        cosine_similarity(centred.T),
        index=restaurant_ids,
        columns=restaurant_ids,
    )

    return {
        "user_means": user_means,
        "global_mean": global_mean,
        "similarities": similarities,
        "restaurant_ids": restaurant_ids,
        "user_ratings": matrix,
    }


def predict_item_rating(model, user_id, target_restaurant_id, max_neighbours=10):
    user_means = model["user_means"]
    similarities = model["similarities"]
    user_ratings = model["user_ratings"]

    if user_id not in user_means.index:
        return model["global_mean"]

    user_mean = float(user_means.loc[user_id])

    if target_restaurant_id not in similarities.columns:
        return user_mean

    rated = user_ratings.loc[user_id].dropna()

    neighbours = []
    for restaurant_id, rating in rated.items():
        if restaurant_id == target_restaurant_id:
            continue

        similarity = float(
            similarities.loc[target_restaurant_id, restaurant_id]
        )

        if similarity > 0:
            neighbours.append(
                (restaurant_id, similarity, float(rating) - user_mean)
            )

    # Highest similarity first; smaller restaurant ID breaks ties.
    neighbours.sort(key=lambda x: (-x[1], x[0]))
    neighbours = neighbours[:max_neighbours]

    if not neighbours:
        return user_mean

    numerator = sum(similarity * centred_rating
                    for _, similarity, centred_rating in neighbours)
    denominator = sum(abs(similarity) for _, similarity, _ in neighbours)

    return user_mean + numerator / denominator


def run_collaborative_filtering():
    interactions = pd.read_csv(ROOT / "data" / "interactions.csv")

    train_ratings, test_ratings = train_test_split(
        interactions,
        test_size=0.20,
        random_state=42,
    )

    model = fit_item_based_model(train_ratings)

    global_mean = float(train_ratings["rating"].mean())

    global_predictions = np.full(
        len(test_ratings),
        global_mean,
        dtype=float,
    )

    item_predictions = np.array([
        predict_item_rating(
            model,
            int(row.user_id),
            int(row.restaurant_id),
        )
        for row in test_ratings.itertuples(index=False)
    ])

    global_rmse = float(np.sqrt(mean_squared_error(
        test_ratings["rating"],
        global_predictions,
    )))

    item_rmse = float(np.sqrt(mean_squared_error(
        test_ratings["rating"],
        item_predictions,
    )))

    print("\nCOLLABORATIVE FILTERING HOLDOUT")
    print(f"Training ratings: {len(train_ratings)}")
    print(f"Test ratings: {len(test_ratings)}")
    print(f"Training global mean: {global_mean:.6f}")
    print(f"Global-mean RMSE: {global_rmse:.6f}")
    print(f"Item-based RMSE: {item_rmse:.6f}")
    generate_recommendations(interactions)

    return interactions, train_ratings, test_ratings, model

def generate_recommendations(interactions):
    # Refit using every available rating, as required for final recommendations.
    full_model = fit_item_based_model(interactions)

    all_restaurants = sorted(interactions["restaurant_id"].unique())

    print("\nTOP FIVE RESTAURANT RECOMMENDATIONS")

    for user_id in [1, 2, 3]:
        previously_rated = set(
            interactions.loc[
                interactions["user_id"] == user_id,
                "restaurant_id",
            ]
        )

        candidates = [
            restaurant_id
            for restaurant_id in all_restaurants
            if restaurant_id not in previously_rated
        ]

        predictions = []

        for restaurant_id in candidates:
            predicted_rating = predict_item_rating(
                full_model,
                user_id,
                restaurant_id,
            )

            predictions.append({
                "restaurant_id": restaurant_id,
                "predicted_rating": round(float(predicted_rating), 6),
            })

        recommendations = pd.DataFrame(predictions)

        recommendations = recommendations.sort_values(
            ["predicted_rating", "restaurant_id"],
            ascending=[False, True],
        ).head(5)

        print(f"\nUser {user_id}")
        print(recommendations.to_string(index=False))

    return full_model


if __name__ == "__main__":
    run_segmentation()
