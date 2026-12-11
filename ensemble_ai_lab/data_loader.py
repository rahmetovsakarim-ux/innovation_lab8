"""Деректерді жүктеу, тексеру және бөлу."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

DATASET_NAME = "Diabetes (sklearn.datasets.load_diabetes)"
TARGET_NAME = "target"

FEATURE_DESCRIPTIONS = {
    "age": "Жасы",
    "sex": "Жынысы",
    "bmi": "Дене салмағының индексі (BMI)",
    "bp": "Орташа артериялық қысым",
    "s1": "tc — жалпы холестерин",
    "s2": "ldl — төмен тығыздықты липопротеидтер",
    "s3": "hdl — жоғары тығыздықты липопротеидтер",
    "s4": "tch — жалпы холестерин / HDL",
    "s5": "ltg — қан сарысуындағы триглицеридтердің логарифмі",
    "s6": "glu — қандағы глюкоза деңгейі",
}

TARGET_DESCRIPTION = (
    "Бастапқы өлшемнен бір жыл өткендегі аурудың даму (прогрессия) деңгейінің сандық көрсеткіші. "
    "Бұл бинарлық «диабет бар/жоқ» белгісі емес — сондықтан есеп регрессия болып табылады."
)

SCALING_NOTE = (
    "Белгілер деректер жиынында алдын ала өңделген: әр баған орташа мәні бойынша центрленіп, "
    "квадраттарының қосындысы 1-ге тең болатындай масштабталған. Сондықтан мәндер шамамен −0.2…0.2 "
    "аралығында, ал «sex» тек екі мән қабылдайды. Бұл бастапқы бірліктер емес."
)


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    test_index: np.ndarray


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """load_diabetes деректерін DataFrame/Series ретінде қайтарады (өзгертпей)."""
    bunch = load_diabetes(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target.copy().rename(TARGET_NAME)
    validate_data(X, y)
    return X, y


def validate_data(X: pd.DataFrame, y: pd.Series) -> None:
    if X.empty or y.empty:
        raise ValueError("Деректер бос.")
    if len(X) != len(y):
        raise ValueError("Белгілер мен мақсатты айнымалы өлшемдері сәйкес емес.")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Деректерде жетіспейтін мәндер бар.")


def full_frame() -> pd.DataFrame:
    X, y = load_data()
    return pd.concat([X, y], axis=1)


def dataset_summary() -> dict:
    X, y = load_data()
    return {
        "name": DATASET_NAME,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "features": list(X.columns),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "target_mean": float(y.mean()),
        "target_std": float(y.std()),
        "missing": int(X.isna().sum().sum() + y.isna().sum()),
    }


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Баған": df.columns,
        "Жетіспейтін мәндер": df.isna().sum().values,
        "Үлесі, %": (df.isna().mean().values * 100).round(2),
    })


def split_data(test_size: float = 0.2, random_state: int = 42) -> Split:
    """Барлық модель үшін ортақ train/test бөлінісі."""
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return Split(X_tr, X_te, y_tr.to_numpy(), y_te.to_numpy(), X_te.index.to_numpy())
