import numpy as np
from sklearn.base import BaseEstimator


def make_bins(X, max_bins=128):
    """Для каждого признака находим границы корзин (по квантилям).
    Если уникальных значений мало, границы ставим между ними."""
    edges = []
    for j in range(X.shape[1]):
        uniq = np.unique(X[:, j])
        if len(uniq) <= max_bins:
            e = (uniq[:-1] + uniq[1:]) / 2
        else:
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, max_bins + 1)[1:-1]))
        edges.append(e)
    return edges


def apply_bins(X, edges):
    """Заменяем значение признака на номер корзины."""
    Xb = np.empty(X.shape, dtype=np.int32)
    for j, e in enumerate(edges):
        Xb[:, j] = np.searchsorted(e, X[:, j], side="left")
    return Xb


class MyDecisionTree(BaseEstimator):
    """Дерево решений (CART).

    Для регрессии критерий - MSE. Для бинарной классификации (метки 0/1)
    используется Джини, но для двух классов он равен 2*p*(1-p), то есть
    удвоенной дисперсии меток. Поэтому разбиение ищется одной и той же формулой,
    а в листе хранится среднее: для регрессии это прогноз, для классификации -
    доля единиц, то есть вероятность класса 1.

    Чтобы не перебирать все пороги, значения признаков заранее раскладываются
    по max_bins корзинам (как в LightGBM / HistGradientBoosting).

    Отличие от sklearn: разбиение, которое совсем не уменьшает ошибку, не делается
    (sklearn такие разбиения делает, они могут пригодиться на следующих уровнях).

    BaseEstimator нужен, чтобы дерево можно было ставить последним шагом в Pipeline
    (sklearn проверяет у шагов get_params и теги).
    """

    def __init__(self, task="classification", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, max_bins=128, random_state=None):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    def _n_features_to_try(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return min(d, int(mf))

    def _best_split(self, Xb, y):
        """Лучшее разбиение узла. Если max_features меньше числа признаков, смотрим
        k случайных признаков. Если среди них нет ни одного разбиения, берём следующие
        k признаков и так далее (так делает sklearn: узел не становится листом только
        из-за того, что случайно попались неподходящие признаки)."""
        d = Xb.shape[1]
        k = self._n_features_to_try(d)
        if k >= d:
            return self._best_split_among(Xb, y, np.arange(d))
        order = self.rng_.permutation(d)
        for start in range(0, d, k):
            split = self._best_split_among(Xb, y, order[start:start + k])
            if split is not None:
                return split
        return None

    def _best_split_among(self, Xb, y, feats):
        """Ищем лучшую пару (признак, порог) сразу по всем признакам из feats."""
        n = Xb.shape[0]
        B = self.max_bins
        # сдвигаем номера корзин, чтобы у каждого признака был свой диапазон,
        # и считаем гистограммы всех признаков одним bincount
        codes = (Xb[:, feats] + np.arange(len(feats)) * B).ravel()
        cnt = np.bincount(codes, minlength=len(feats) * B).reshape(len(feats), B)
        s = np.bincount(codes, weights=np.repeat(y, len(feats)),
                        minlength=len(feats) * B).reshape(len(feats), B)
        # слева от порога t все корзины <= t
        n_left = np.cumsum(cnt, axis=1)[:, :-1]
        s_left = np.cumsum(s, axis=1)[:, :-1]
        n_right = n - n_left
        s_right = s.sum(axis=1, keepdims=True) - s_left
        ok = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        if not ok.any():
            return None
        # уменьшение суммы квадратов отклонений = sL^2/nL + sR^2/nR - S^2/n
        with np.errstate(divide="ignore", invalid="ignore"):
            score = s_left ** 2 / n_left + s_right ** 2 / n_right
        score[~ok] = -np.inf
        f, t = np.unravel_index(np.argmax(score), score.shape)
        base = y.sum() ** 2 / n
        if score[f, t] - base <= 1e-9 * (abs(base) + 1):
            return None
        return feats[f], t

    def fit(self, X, y, edges=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.rng_ = np.random.default_rng(self.random_state)
        # границы корзин можно передать снаружи (бустинг так экономит время)
        self.edges_ = make_bins(X, self.max_bins) if edges is None else edges
        Xb = apply_bins(X, self.edges_)
        max_depth = np.inf if self.max_depth is None else self.max_depth

        feature, threshold, left, right, value = [], [], [], [], []

        def new_node(v):
            feature.append(-1)
            threshold.append(np.nan)
            left.append(-1)
            right.append(-1)
            value.append(v)
            return len(value) - 1

        root = new_node(y.mean())
        stack = [(root, np.arange(len(y)), 0)]  # обходим дерево без рекурсии
        while stack:
            node, idx, depth = stack.pop()
            yi = y[idx]
            if (depth >= max_depth or len(idx) < self.min_samples_split
                    or len(idx) < 2 * self.min_samples_leaf or yi.min() == yi.max()):
                continue  # остаётся листом
            split = self._best_split(Xb[idx], yi)
            if split is None:
                continue
            j, t = split
            go_left = Xb[idx, j] <= t
            l_node = new_node(yi[go_left].mean())
            r_node = new_node(yi[~go_left].mean())
            feature[node] = j
            # номер корзины переводим обратно в обычный порог: x <= threshold -> влево
            threshold[node] = self.edges_[j][t]
            left[node], right[node] = l_node, r_node
            stack.append((l_node, idx[go_left], depth + 1))
            stack.append((r_node, idx[~go_left], depth + 1))

        self.feature_ = np.array(feature)
        self.threshold_ = np.array(threshold)
        self.left_ = np.array(left)
        self.right_ = np.array(right)
        self.value_ = np.array(value)
        return self

    def apply(self, X):
        """Номер листа для каждого объекта. Все объекты спускаются по дереву
        одновременно, цикл идёт только по глубине."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = np.where(self.feature_[node] >= 0)[0]
        while len(active):
            nd = node[active]
            go_left = X[active, self.feature_[nd]] <= self.threshold_[nd]
            node[active] = np.where(go_left, self.left_[nd], self.right_[nd])
            active = active[self.feature_[node[active]] >= 0]
        return node

    def predict_proba(self, X):
        p = self.value_[self.apply(X)]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        v = self.value_[self.apply(X)]
        if self.task == "classification":
            return (v > 0.5).astype(int)
        return v

    @property
    def n_leaves(self):
        return int((self.feature_ < 0).sum())

    @property
    def depth(self):
        d = np.zeros(len(self.feature_), dtype=int)
        for i in range(len(self.feature_)):
            if self.feature_[i] >= 0:
                d[self.left_[i]] = d[self.right_[i]] = d[i] + 1
        return int(d.max())
