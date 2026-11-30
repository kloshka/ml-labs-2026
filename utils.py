"""Общие функции для всех лабораторных.

Здесь лежит то, что одинаково во всех пяти работах: загрузка данных,
разбиение на train/test, подготовка признаков и подсчёт метрик.
Вынес это в отдельный файл, чтобы во всех ноутбуках была одна и та же
тестовая выборка и одинаковые признаки, иначе результаты разных алгоритмов
нельзя было бы сравнивать.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# Загрузка и разбиение
# ---------------------------------------------------------------------------

def load_coupon():
    """In-Vehicle Coupon Recommendation. Полные дубликаты строк удаляем сразу,
    чтобы одна и та же строка не попала одновременно в train и test."""
    df = pd.read_csv(DATA_DIR / "coupon.csv")
    # в pandas 3 строки по умолчанию имеют тип str, приводим к object,
    # чтобы дальше одинаково работали select_dtypes и OneHotEncoder
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return df.drop_duplicates().reset_index(drop=True)


def load_miami():
    """Miami Housing 2016 (продажи домов в Майами за 2016 год)."""
    return pd.read_csv(DATA_DIR / "miami_housing.csv")


def split_coupon(df):
    """80/20 со стратификацией по целевой переменной Y."""
    X = df.drop(columns="Y")
    y = df["Y"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def split_miami(df):
    """80/20 с группировкой по PARCELNO: некоторые дома продавались дважды,
    и оба раза должны оказаться в одной части. Сам PARCELNO это просто номер
    участка, в признаки он не идёт."""
    X = df.drop(columns=["SALE_PRC", "PARCELNO"])
    y = df["SALE_PRC"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=df["PARCELNO"]))
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


# ---------------------------------------------------------------------------
# Признаки: купоны
# ---------------------------------------------------------------------------

# порядок для категорий, у которых он есть
FREQ_MAP = {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4}
AGE_MAP = {"below21": 18, "21": 21, "26": 26, "31": 31, "36": 36, "41": 41, "46": 46, "50plus": 55}
INCOME_MAP = {"Less than $12500": 6, "$12500 - $24999": 19, "$25000 - $37499": 31,
              "$37500 - $49999": 44, "$50000 - $62499": 56, "$62500 - $74999": 69,
              "$75000 - $87499": 81, "$87500 - $99999": 94, "$100000 or More": 110}
EDU_MAP = {"Some High School": 0, "High School Graduate": 1, "Some college - no degree": 2,
           "Associates degree": 3, "Bachelors degree": 4,
           "Graduate degree (Masters or Doctorate)": 5}
TIME_MAP = {"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18, "10PM": 22}
EXPIRATION_MAP = {"2h": 2, "1d": 24}
FREQ_COLS = ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]
# какой столбец "как часто ходит" соответствует типу купона
COUPON_TO_FREQ = {"Bar": "Bar", "Coffee House": "CoffeeHouse",
                  "Carry out & Take away": "CarryAway",
                  "Restaurant(<20)": "RestaurantLessThan20",
                  "Restaurant(20-50)": "Restaurant20To50"}


def coupon_basic(X):
    """Бейзлайн-подготовка: пропуски в текстовых столбцах заменяем на 'unknown',
    больше ничего не трогаем."""
    X = X.copy()
    obj = X.select_dtypes(include="object").columns
    X[obj] = X[obj].fillna("unknown")
    return X


def coupon_features(X, ordinal=True, new_features=True, drop_useless=True):
    """Улучшенная подготовка признаков (гипотезы из ЛР1).

    ordinal      - упорядоченные категории (частота посещений, возраст, доход,
                   образование, время, срок купона) переводим в числа
    new_features - добавляем coupon_freq (как часто человек ходит именно в такое
                   заведение, на какое пришёл купон) и coupon_dist (0/1/2 - насколько далеко)
    drop_useless - выкидываем car (99% пропусков), toCoupon_GEQ5min (константа)
                   и direction_opp (всегда равен 1 - direction_same)
    """
    X = X.copy()
    if ordinal or new_features:
        for c in FREQ_COLS:
            # пропусков мало (около 1-2%), ставлю среднюю категорию "1~3" ("1-3 раза в месяц").
            # Это не мода: у Bar чаще всего never, у CoffeeHouse less1, но на 1% строк разница не важна
            X[c] = X[c].fillna("1~3")
    if new_features:
        freq_num = X[FREQ_COLS].apply(lambda s: s.map(FREQ_MAP)).to_numpy()
        col_idx = X["coupon"].map(COUPON_TO_FREQ).map(FREQ_COLS.index).to_numpy()
        X["coupon_freq"] = freq_num[np.arange(len(X)), col_idx]
        X["coupon_dist"] = X["toCoupon_GEQ15min"] + X["toCoupon_GEQ25min"]
    if ordinal:
        for c in FREQ_COLS:
            X[c] = X[c].map(FREQ_MAP)
        X["age"] = X["age"].map(AGE_MAP)
        X["income"] = X["income"].map(INCOME_MAP)
        X["education"] = X["education"].map(EDU_MAP)
        X["time"] = X["time"].map(TIME_MAP)
        X["expiration"] = X["expiration"].map(EXPIRATION_MAP)
    if drop_useless:
        X = X.drop(columns=["car", "toCoupon_GEQ5min", "direction_opp"])
    obj = X.select_dtypes(include="object").columns
    X[obj] = X[obj].fillna("unknown")
    return X


# ---------------------------------------------------------------------------
# Признаки: Майами
# ---------------------------------------------------------------------------

SKEWED_COLS = ["LND_SQFOOT", "TOT_LVG_AREA", "SPEC_FEAT_VAL", "RAIL_DIST", "OCEAN_DIST",
               "WATER_DIST", "CNTR_DIST", "SUBCNTR_DI", "HWY_DIST"]


def miami_features(X, log_features=True, new_features=True):
    """Улучшенная подготовка признаков для Майами.

    log_features - логарифм от площадей и расстояний (у них очень длинный правый хвост)
    new_features - доля жилой площади от участка, флаг "есть доп. постройки"
                   и повёрнутые координаты (lat+lon, lat-lon), чтобы деревьям было
                   проще делить карту не только по горизонтали/вертикали
    """
    X = X.copy()
    if new_features:
        X["living_ratio"] = X["TOT_LVG_AREA"] / X["LND_SQFOOT"]
        X["has_spec"] = (X["SPEC_FEAT_VAL"] > 0).astype(int)
        X["lat_plus_lon"] = X["LATITUDE"] + X["LONGITUDE"]
        X["lat_minus_lon"] = X["LATITUDE"] - X["LONGITUDE"]
    if log_features:
        for c in SKEWED_COLS:
            X[c] = np.log1p(X[c])
    return X


# ---------------------------------------------------------------------------
# Препроцессор: one-hot для текстовых столбцов, числа масштабируем или оставляем
# ---------------------------------------------------------------------------

def make_preprocessor(scale=False):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         make_column_selector(dtype_include=object)),
        ("num", num, make_column_selector(dtype_exclude=object)),
    ])


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def clf_metrics(y_true, proba, threshold=0.5):
    """ROC-AUC считаем по вероятностям, остальное по меткам с порогом 0.5."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "F1": f1_score(y_true, pred),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred),
        "Recall": recall_score(y_true, pred),
    }


def reg_metrics(y_true, pred):
    return {
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, pred)),
        "R2": r2_score(y_true, pred),
        "MAPE": mean_absolute_percentage_error(y_true, pred),
    }


def eval_clf(model, X_test, y_test):
    return clf_metrics(y_test, model.predict_proba(X_test)[:, 1])


def eval_reg(model, X_test, y_test):
    return reg_metrics(y_test, model.predict(X_test))


def save_results(rows, name):
    """rows - таблица (или список словарей) с колонками algorithm, task, model и метриками."""
    RESULTS_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df
