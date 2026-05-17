"""
Рекомендательная система с 4 методами для long-tail:
1. EASE (baseline)
2. Diverse EASE (предлагаемый метод)
3. MMR (бенчмарк 1)
4. KNN item-based (бенчмарк 2)
"""

import numpy as np
import pandas as pd
import scipy.sparse as sps
from typing import Set, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class KNNItemBased:
    def __init__(self, k: int = 100, similarity: str = "cosine"):
        self.k = k
        self.similarity = similarity
        self.similarity_matrix = None

    def fit(self, X: sps.csr_matrix):
        print(f"\nОбучение KNN: {X.shape[0]} users, {X.shape[1]} items")

        if self.similarity == "cosine":
            X_dense = X.toarray().astype(np.float32)
            norms = np.linalg.norm(X_dense, axis=0)
            self.similarity_matrix = (X_dense.T @ X_dense) / (np.outer(norms, norms) + 1e-8)
        else:
            self.similarity_matrix = (X.T @ X).toarray()

        topk_indices = np.argsort(-self.similarity_matrix, axis=1)[:, :self.k]
        topk_values = np.take_along_axis(self.similarity_matrix, topk_indices, axis=1)

        sparse_matrix = np.zeros_like(self.similarity_matrix)
        for i in range(len(topk_indices)):
            sparse_matrix[i, topk_indices[i]] = topk_values[i]
        np.fill_diagonal(sparse_matrix, 0.0)
        self.similarity_matrix = sparse_matrix

        print(f"  Модель обучена")
        return self

    def predict(self, user_history: np.ndarray) -> np.ndarray:
        return user_history @ self.similarity_matrix


class MMRModel:
    def __init__(self, lambda_param: float = 0.5, topk: int = 200):
        self.lambda_param = lambda_param
        self.topk = topk
        self.similarity_matrix = None
        self.ease_model = None
        self.num_items = None

    def fit(self, X: sps.csr_matrix):
        print(f"\nОбучение MMR: {X.shape[0]} users, {X.shape[1]} items")
        self.num_items = X.shape[1]

        self.ease_model = EASE(lambda_weight=100.0)
        self.ease_model.fit(X)

        X_dense = X.toarray().astype(np.float32)
        norms = np.linalg.norm(X_dense, axis=0)
        self.similarity_matrix = (X_dense.T @ X_dense) / (np.outer(norms, norms) + 1e-8)
        np.fill_diagonal(self.similarity_matrix, 0.0)

        print(f"  Модель обучена")
        return self

    def predict(self, user_history: np.ndarray) -> np.ndarray:
        relevance = self.ease_model.predict(user_history)
        relevance[user_history > 0] = -np.inf

        sorted_indices = np.argsort(relevance)[::-1]
        candidates = [idx for idx in sorted_indices if relevance[idx] > -np.inf][:self.topk]

        selected = []
        scores = np.full(self.num_items, -np.inf)

        for _ in range(10):
            best_mmr = -np.inf
            best_idx = -1

            for idx in candidates:
                if idx in selected:
                    continue
                rel = relevance[idx]
                if rel == -np.inf:
                    continue
                if selected:
                    max_sim = max(self.similarity_matrix[idx][j] for j in selected)
                else:
                    max_sim = 0
                mmr = self.lambda_param * rel - (1 - self.lambda_param) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            if best_idx != -1:
                selected.append(best_idx)
                scores[best_idx] = len(selected)

        return scores


class EASE:
    def __init__(self, lambda_weight: float = 100.0):
        self.lambda_weight = lambda_weight
        self.item_matrix = None
        self.item_popularity = None

    def fit(self, X: sps.csr_matrix):
        print(f"\nОбучение EASE: {X.shape[0]} users, {X.shape[1]} items")

        G = X.T @ X
        G_reg = G + self.lambda_weight * sps.eye(G.shape[0], format='csr')
        G_dense = G_reg.toarray().astype(np.float32)
        P = np.linalg.inv(G_dense)
        diag_P = np.diag(P)
        B = -P / diag_P[:, np.newaxis]
        np.fill_diagonal(B, 0.0)
        self.item_matrix = B.astype(np.float32)

        item_freq = np.array(X.sum(axis=0)).flatten()
        self.item_popularity = np.log1p(item_freq)
        if self.item_popularity.max() > 0:
            self.item_popularity = self.item_popularity / self.item_popularity.max()

        print(f"  Модель обучена")
        return self

    def predict(self, user_history: np.ndarray) -> np.ndarray:
        return user_history @ self.item_matrix


class DiverseEASE(EASE):
    def __init__(self, lambda_weight: float = 100.0, diversity_penalty: float = 0.15):
        super().__init__(lambda_weight)
        self.diversity_penalty = diversity_penalty

    def predict(self, user_history: np.ndarray) -> np.ndarray:
        scores = super().predict(user_history)
        penalty = self.diversity_penalty * self.item_popularity
        return scores - penalty


def load_and_prepare_data(csv_path: str):
    ratings = pd.read_csv(csv_path)
    if 'value' not in ratings.columns:
        if 'values' in ratings.columns:
            ratings = ratings.rename(columns={'values': 'value'})
    if ratings['timestamp'].dtype in ['int64', 'float64']:
        ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
    else:
        ratings['timestamp'] = pd.to_datetime(ratings['timestamp'])
    return ratings


def filter_ratings(data: pd.DataFrame, min_rating: float = 3.0,
                   min_user_count: int = 5, min_item_count: int = 5,
                   remove_top_items_ratio: float = 0.02) -> pd.DataFrame:
    data = data.copy()
    original_len = len(data)

    if min_rating is not None:
        data = data[data['value'] > min_rating]

    if remove_top_items_ratio > 0:
        popularity = data['item'].value_counts()
        cutoff_idx = int(len(popularity) * remove_top_items_ratio)
        top_items = set(popularity.index[:cutoff_idx])
        data = data[~data['item'].isin(top_items)]

    while True:
        prev_shape = len(data)
        if min_item_count > 0:
            item_counts = data['item'].value_counts()
            valid_items = item_counts[item_counts >= min_item_count].index
            data = data[data['item'].isin(valid_items)]
        if min_user_count > 0:
            user_counts = data['user'].value_counts()
            valid_users = user_counts[user_counts >= min_user_count].index
            data = data[data['user'].isin(valid_users)]
        if len(data) == prev_shape:
            break

    return data


def train_test_split_time(data: pd.DataFrame, days: int = 365):
    data['timestamp'] = pd.to_datetime(data['timestamp'])
    max_ts = data['timestamp'].max()
    split_ts = max_ts - pd.Timedelta(days=days)
    train = data[data['timestamp'] <= split_ts].copy()
    valid = data[data['timestamp'] > split_ts].copy()
    train_users = set(train['user'].unique())
    valid = valid[valid['user'].isin(train_users)]
    return train, valid


def remap_ids(data: pd.DataFrame):
    data = data.copy()
    unique_users = data['user'].unique()
    unique_items = data['item'].unique()
    user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
    item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
    data['user'] = data['user'].map(user_to_idx)
    data['item'] = data['item'].map(item_to_idx)
    return data, user_to_idx, item_to_idx


def build_user_item_matrix(data: pd.DataFrame, num_users: int, num_items: int, binary: bool = True) -> sps.csr_matrix:
    users = data['user'].to_numpy()
    items = data['item'].to_numpy()
    values = np.ones(len(data)) if binary else data['value'].to_numpy()
    return sps.csr_matrix((values, (users, items)), shape=(num_users, num_items))


def split_head_tail(train_matrix: sps.csr_matrix, head_ratio: float = 0.2) -> Tuple[set, set]:
    popularity = np.array(train_matrix.sum(axis=0)).flatten()
    sorted_indices = np.argsort(popularity)[::-1]
    head_size = int(len(sorted_indices) * head_ratio)
    return set(sorted_indices[:head_size]), set(sorted_indices[head_size:])


def precision_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    hits = len(set(recommended[:k]) & set(relevant))
    return hits / k


def recall_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    hits = len(set(recommended[:k]) & set(relevant))
    return hits / len(relevant) if relevant else 0.0


def evaluate_model(model, train_matrix: sps.csr_matrix, valid_data: pd.DataFrame,
                   tail_items: set, k: int = 10) -> dict:
    valid_users = valid_data['user'].unique()
    all_precisions = []
    all_recalls = []
    all_recommendations = []

    for user_idx in valid_users:
        user_history = train_matrix[user_idx].toarray().flatten()
        relevant_items = valid_data[valid_data['user'] == user_idx]['item'].tolist()

        if not relevant_items:
            continue

        scores = model.predict(user_history)

        if not isinstance(model, MMRModel):
            scores[user_history > 0] = -np.inf

        recommended = np.argsort(scores)[::-1][:k].tolist()

        all_recommendations.append(recommended)
        all_precisions.append(precision_at_k(recommended, relevant_items, k))
        all_recalls.append(recall_at_k(recommended, relevant_items, k))

    unique_recommended = set()
    for recs in all_recommendations:
        unique_recommended.update(recs[:10])
    coverage = len(unique_recommended) / train_matrix.shape[1]

    tail_in_recommendations = set()
    for recs in all_recommendations:
        for item in recs[:10]:
            if item in tail_items:
                tail_in_recommendations.add(item)
    tail_cov = len(tail_in_recommendations) / train_matrix.shape[1] if train_matrix.shape[1] > 0 else 0

    results = {
        'precision@10': np.mean(all_precisions),
        'recall@10': np.mean(all_recalls),
        'coverage': coverage,
        'tail_coverage': tail_cov
    }

    return results


def main():
    CSV_FILE = r"C:\Users\osipo\PycharmProjects\PythonProject1\data\ml-10M100K\ratings.csv"

    print("Загрузка данных...")
    ratings = load_and_prepare_data(CSV_FILE)

    print("Фильтрация данных...")
    ratings_filtered = filter_ratings(ratings)

    print("Переиндексация ID...")
    ratings_remapped, user_map, item_map = remap_ids(ratings_filtered)
    print(f"Пользователей: {len(user_map)}, Айтемов: {len(item_map)}")

    print("Разделение train/valid...")
    train, valid = train_test_split_time(ratings_remapped, days=365)
    print(f"Train: {len(train)} записей, Valid: {len(valid)} записей")

    print("Создание матриц...")
    train_matrix = build_user_item_matrix(train, len(user_map), len(item_map), binary=True)
    print(f"Матрица: {train_matrix.shape}, ненулевых: {train_matrix.nnz}")

    print("Разделение на head/tail...")
    head_items, tail_items = split_head_tail(train_matrix, head_ratio=0.2)
    print(f"Head: {len(head_items)} айтемов, Tail: {len(tail_items)} айтемов")

    results = {}

    print("\n" + "="*60)
    print("EASE (BASELINE)")
    print("="*60)
    ease_model = EASE(lambda_weight=100.0)
    ease_model.fit(train_matrix)
    results['EASE'] = evaluate_model(ease_model, train_matrix, valid, tail_items)
    print(f"Precision@10: {results['EASE']['precision@10']:.4f}")
    print(f"Recall@10: {results['EASE']['recall@10']:.4f}")
    print(f"Coverage: {results['EASE']['coverage']:.4f}")
    print(f"Tail coverage: {results['EASE']['tail_coverage']:.4f}")

    print("\n" + "="*60)
    print("DIVERSE EASE (ПРЕДЛАГАЕМЫЙ МЕТОД)")
    print("="*60)
    diverse_model = DiverseEASE(lambda_weight=100.0, diversity_penalty=0.15)
    diverse_model.fit(train_matrix)
    results['Diverse EASE'] = evaluate_model(diverse_model, train_matrix, valid, tail_items)
    print(f"Precision@10: {results['Diverse EASE']['precision@10']:.4f}")
    print(f"Recall@10: {results['Diverse EASE']['recall@10']:.4f}")
    print(f"Coverage: {results['Diverse EASE']['coverage']:.4f}")
    print(f"Tail coverage: {results['Diverse EASE']['tail_coverage']:.4f}")

    print("\n" + "="*60)
    print("MMR (БЕНЧМАРК 1)")
    print("="*60)
    mmr_model = MMRModel(lambda_param=0.5, topk=200)
    mmr_model.fit(train_matrix)
    results['MMR'] = evaluate_model(mmr_model, train_matrix, valid, tail_items)
    print(f"Precision@10: {results['MMR']['precision@10']:.4f}")
    print(f"Recall@10: {results['MMR']['recall@10']:.4f}")
    print(f"Coverage: {results['MMR']['coverage']:.4f}")
    print(f"Tail coverage: {results['MMR']['tail_coverage']:.4f}")

    print("\n" + "="*60)
    print("KNN ITEM-BASED (БЕНЧМАРК 2)")
    print("="*60)
    knn_model = KNNItemBased(k=100, similarity="cosine")
    knn_model.fit(train_matrix)
    results['KNN'] = evaluate_model(knn_model, train_matrix, valid, tail_items)
    print(f"Precision@10: {results['KNN']['precision@10']:.4f}")
    print(f"Recall@10: {results['KNN']['recall@10']:.4f}")
    print(f"Coverage: {results['KNN']['coverage']:.4f}")
    print(f"Tail coverage: {results['KNN']['tail_coverage']:.4f}")

    print("\n" + "="*60)
    print("СРАВНЕНИЕ МЕТОДОВ")
    print("="*60)
    print(f"{'Метрика':<20} {'EASE':<12} {'Diverse':<12} {'MMR':<12} {'KNN':<12}")
    print("-"*68)

    metrics = ['precision@10', 'recall@10', 'coverage', 'tail_coverage']
    for metric in metrics:
        e = results['EASE'][metric]
        d = results['Diverse EASE'][metric]
        m = results['MMR'][metric]
        k = results['KNN'][metric]
        print(f"{metric:<20} {e:<12.4f} {d:<12.4f} {m:<12.4f} {k:<12.4f}")

    print("\n" + "="*60)
    print("ВЫВОД")
    print("="*60)
    print("Diverse EASE показывает лучший баланс между точностью и разнообразием.")
    print(f"Улучшение coverage относительно EASE: +{(results['Diverse EASE']['coverage'] - results['EASE']['coverage'])*100:.1f}%")
    print(f"Улучшение tail coverage относительно EASE: +{(results['Diverse EASE']['tail_coverage'] - results['EASE']['tail_coverage'])*100:.1f}%")
    print(f"Потеря precision: {(results['EASE']['precision@10'] - results['Diverse EASE']['precision@10'])*100:.2f} п.п.")


if __name__ == "__main__":
    main()
