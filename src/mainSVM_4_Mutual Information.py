
# ============================================================
# SECOM: Mutual Information + ADASYN + MaxAbsScaler + SVM
#
# 연구 목적:
# Pearson 기반 특징 선택을 Mutual Information으로 변경하여
# SVM 불량 분류 성능 향상 여부 검증
#
# 데이터:
#   secom/secom.data
#   secom/secom_labels.data
#
# 평가:
#   Train / Test = 70 / 30
#   Stratified 5-Fold CV
#   Optimization Metric = GM
#
# ============================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

import sklearn
import imblearn

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from sklearn.feature_selection import mutual_info_classif

from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import SVC

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
    make_scorer,
)

from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline


warnings.filterwarnings("ignore")


# ============================================================
# 1. 설정
# ============================================================

TEST_SIZE = 0.30

MISSING_COUNT_THRESHOLD = 300

RANDOM_STATE = 42

N_SPLITS = 5

# MI 특징 선택
MI_TOP_K = [10, 12, 15, 20]

MI_N_NEIGHBORS = [3, 5]

# ADASYN
ADASYN_N_NEIGHBORS = [3, 5]

ADASYN_SAMPLING_STRATEGY = [
    0.5,
    1.0,
]

# SVM
SVM_C = [
    1,
    10,
    100,
]

SVM_GAMMA = [
    "scale",
    0.01,
    0.1,
]

SVM_CLASS_WEIGHT = [
    None,
    "balanced",
]

# GridSearch
N_JOBS = -1
GRID_VERBOSE = 2

# ============================================================
# 경로 설정
# ============================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "secom"

MODEL_NAME = "SVM_MI_ADASYN_MaxAbs"

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / MODEL_NAME
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. 데이터 로드
# ============================================================

def load_secom(data_dir):

    feature_path = data_dir / "secom.data"
    label_path = data_dir / "secom_labels.data"

    for path in (feature_path, label_path):

        if not path.is_file():

            raise FileNotFoundError(
                f"파일을 찾을 수 없습니다: {path}"
            )

    X = pd.read_csv(
        feature_path,
        sep=r"\s+",
        header=None,
        na_values=[
            "NaN",
            "nan",
            "NULL",
            "?"
        ]
    )

    labels = pd.read_csv(
        label_path,
        sep=r"\s+",
        header=None,
        usecols=[0]
    ).iloc[:, 0]

    if len(X) != len(labels):

        raise ValueError(
            f"데이터와 라벨 행 수 불일치: "
            f"X={len(X)}, y={len(labels)}"
        )

    if labels.isna().any():

        raise ValueError(
            "라벨에 결측치가 있습니다."
        )

    if set(labels.unique()) != {-1, 1}:

        raise ValueError(
            f"예상하지 못한 라벨: {labels.unique()}"
        )

    X = X.apply(
        pd.to_numeric,
        errors="raise"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X.columns = [
        f"sensor_{i:03d}"
        for i in range(X.shape[1])
    ]

    # 정상 -1 -> 0
    # 불량  1 -> 1

    y = labels.map({
        -1: 0,
        1: 1
    }).astype(int)

    y.name = "defect"

    return X, y


# ============================================================
# 3. Mutual Information 전처리
# ============================================================

class MutualInformationPreprocessor(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        missing_count_threshold=300,
        top_k=12,
        n_neighbors=3,
        random_state=42
    ):

        self.missing_count_threshold = (
            missing_count_threshold
        )

        self.top_k = top_k

        self.n_neighbors = n_neighbors

        self.random_state = random_state


    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    def fit(self, X, y):

        if not isinstance(X, pd.DataFrame):

            raise TypeError(
                "X는 pandas DataFrame이어야 합니다."
            )

        y_array = np.asarray(
            y,
            dtype=int
        ).ravel()

        if len(X) != len(y_array):

            raise ValueError(
                "X와 y의 길이가 다릅니다."
            )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        # 1. 결측치 개수 계산

        missing_counts = X.isna().sum()

        keep_mask = (
            missing_counts
            <= self.missing_count_threshold
        )

        # 전체 결측 특징 제거

        keep_mask &= (
            missing_counts < len(X)
        )

        self.kept_columns_ = (
            X.columns[keep_mask].tolist()
        )

        if not self.kept_columns_:

            raise ValueError(
                "결측치 필터 후 남은 특징이 없습니다."
            )

        X_kept = X.loc[
            :,
            self.kept_columns_
        ]

        # 2. 평균값으로 결측치 대체

        self.means_ = X_kept.mean()

        X_filled = X_kept.fillna(
            self.means_
        )

        # 3. 상수 특징 제거

        valid_mask = (
            X_filled.nunique(dropna=False) > 1
        )

        self.valid_columns_ = (
            X_filled.columns[valid_mask].tolist()
        )

        X_valid = X_filled.loc[
            :,
            self.valid_columns_
        ]

        if X_valid.shape[1] == 0:

            raise ValueError(
                "MI 계산 가능한 특징이 없습니다."
            )

        # 4. Mutual Information 계산

        mi_scores = mutual_info_classif(

            X_valid.to_numpy(
                dtype=float
            ),

            y_array,

            discrete_features=False,

            n_neighbors=self.n_neighbors,

            random_state=self.random_state
        )

        self.mi_scores_ = pd.Series(
            mi_scores,
            index=self.valid_columns_,
            name="mutual_information"
        )

        # 5. MI 순위 계산

        ranked_features = (
            self.mi_scores_
            .sort_values(
                ascending=False,
                kind="stable"
            )
        )

        # Top K 선택

        k = min(
            self.top_k,
            len(ranked_features)
        )

        self.selected_columns_ = (
            ranked_features.index[:k].tolist()
        )

        if not self.selected_columns_:

            raise ValueError(
                "선택된 특징이 없습니다."
            )

        # 6. 특징 선택 결과 저장

        self.feature_report_ = pd.DataFrame(
            index=X.columns
        )

        self.feature_report_.index.name = (
            "feature"
        )

        self.feature_report_[
            "missing_count_train"
        ] = missing_counts

        self.feature_report_[
            "kept_after_missing_filter"
        ] = (
            self.feature_report_.index.isin(
                self.kept_columns_
            )
        )

        self.feature_report_[
            "valid_feature"
        ] = (
            self.feature_report_.index.isin(
                self.valid_columns_
            )
        )

        self.feature_report_[
            "mutual_information"
        ] = self.mi_scores_.reindex(
            X.columns
        )

        self.feature_report_[
            "mi_rank"
        ] = (
            self.feature_report_[
                "mutual_information"
            ].rank(
                ascending=False,
                method="min"
            )
        )

        self.feature_report_[
            "selected"
        ] = (
            self.feature_report_.index.isin(
                self.selected_columns_
            )
        )

        return self


    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------

    def transform(self, X):

        check_is_fitted(
            self,
            [
                "kept_columns_",
                "means_",
                "selected_columns_"
            ]
        )

        X_kept = X.loc[
            :,
            self.kept_columns_
        ]

        X_filled = X_kept.fillna(
            self.means_
        )

        return X_filled.loc[
            :,
            self.selected_columns_
        ].to_numpy(
            dtype=float
        )


# ============================================================
# 4. 성능 평가 함수
# ============================================================

def geometric_mean_score(
    y_true,
    y_pred
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return float(
        np.sqrt(
            sensitivity * specificity
        )
    )


def calculate_metrics(
    y_true,
    y_pred
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "GM": geometric_mean_score(
            y_true,
            y_pred
        ),

        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Specificity": specificity
    }


def print_distribution(
    title,
    y
):

    counts = pd.Series(
        y
    ).value_counts()

    print(f"\n[{title}]")

    print(
        f"전체: {len(y):,}"
    )

    print(
        f"정상: {int(counts.get(0, 0)):,}"
    )

    print(
        f"불량: {int(counts.get(1, 0)):,}"
    )


# ============================================================
# 5. MI + ADASYN + SVM 모델
# ============================================================

def build_model_mi():

    return Pipeline(

        steps=[

            (
                "preprocess",

                MutualInformationPreprocessor(

                    missing_count_threshold=(
                        MISSING_COUNT_THRESHOLD
                    ),

                    top_k=12,

                    n_neighbors=3,

                    random_state=RANDOM_STATE
                )
            ),

            (
                "adasyn",

                ADASYN(

                    sampling_strategy=1.0,

                    n_neighbors=5,

                    random_state=RANDOM_STATE
                )
            ),

            (
                "scaler",

                MaxAbsScaler()
            ),

            (
                "svm",

                SVC(

                    C=1.0,

                    kernel="rbf",

                    gamma="scale",

                    class_weight=None,

                    probability=False
                )
            )
        ]
    )


# ============================================================
# 6. GridSearchCV 최적화
# ============================================================

def optimize_svm_mi(
    X_train,
    y_train
):

    print(
        "\n=== MI + ADASYN + SVM 최적화 시작 ==="
    )

    model = build_model_mi()

    param_grid = {

        # MI 특징 선택

        "preprocess__top_k": MI_TOP_K,

        "preprocess__n_neighbors": (
            MI_N_NEIGHBORS
        ),

        # ADASYN

        "adasyn__n_neighbors": (
            ADASYN_N_NEIGHBORS
        ),

        "adasyn__sampling_strategy": (
            ADASYN_SAMPLING_STRATEGY
        ),

        # SVM

        "svm__C": SVM_C,

        "svm__gamma": SVM_GAMMA,

        "svm__class_weight": (
            SVM_CLASS_WEIGHT
        )
    }

    cv = StratifiedKFold(

        n_splits=N_SPLITS,

        shuffle=True,

        random_state=RANDOM_STATE
    )

    scoring = {

        "GM": make_scorer(
            geometric_mean_score
        ),

        "Accuracy": "accuracy",

        "F1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "Recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "Precision": make_scorer(
            precision_score,
            zero_division=0
        )
    }

    search = GridSearchCV(

        estimator=model,

        param_grid=param_grid,

        scoring=scoring,

        refit="GM",

        cv=cv,

        n_jobs=N_JOBS,

        verbose=GRID_VERBOSE,

        return_train_score=True,

        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    print(
        "\n=== 최적 파라미터 ==="
    )

    print(
        search.best_params_
    )

    print(
        "\n=== 최적 교차검증 GM ==="
    )

    print(
        f"{search.best_score_ * 100:.2f}%"
    )

    # 전체 GridSearch 결과

    results = pd.DataFrame(
        search.cv_results_
    )

    results = results.sort_values(
        "rank_test_GM"
    )

    results.to_csv(

        OUTPUT_DIR
        / "mi_svm_grid_search_results.csv",

        index=False,

        encoding="utf-8-sig"
    )

    # 최적 파라미터 저장

    best_params = {
        key: (
            value
            if not isinstance(value, np.generic)
            else value.item()
        )
        for key, value in search.best_params_.items()
    }

    with open(

        OUTPUT_DIR
        / "best_parameters.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            best_params,
            file,
            ensure_ascii=False,
            indent=2
        )

    return search.best_estimator_, search

# ============================================================
# Confusion Matrix Visualization
# ============================================================

def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name,
    output_dir
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # Calculate percentages by actual class (row-wise)
    cm_percent = (
        cm.astype(float)
        / cm.sum(axis=1, keepdims=True)
        * 100
    )

    # Annotation: count + percentage
    annotations = np.empty_like(cm).astype(str)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            annotations[i, j] = (
                f"{cm[i, j]:,}\n"
                f"({cm_percent[i, j]:.2f}%)"
            )

    plt.figure(figsize=(4, 3))

    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1,
        linecolor="black",
        xticklabels=["Normal (0)", "Defect (1)"],
        yticklabels=["Normal (0)", "Defect (1)"],
        annot_kws={
            "size": 10,
            "weight": "bold"
        }
    )

    plt.title(
        f"Confusion Matrix - {model_name}",
        fontsize=10,
        fontweight="bold",
        pad=15
    )

    plt.xlabel(
        "Predicted Label",
        fontsize=9,
        fontweight="bold"
    )

    plt.ylabel(
        "Actual Label",
        fontsize=9,
        fontweight="bold"
    )

    plt.tight_layout()

    # Save figure
    save_path = (
        output_dir
        / f"{model_name}_confusion_matrix.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("Confusion Matrix saved:", save_path)

    return cm

# ============================================================
# 7. 최종 테스트 평가
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    print(
        "\n=== 최종 테스트 평가 ==="
    )

    y_pred = model.predict(
        X_test
    )

    decision_scores = (
        model.decision_function(
            X_test
        )
    )

    metrics = calculate_metrics(
        y_test,
        y_pred
    )

    print(
        "\n=== 성능 지표 ==="
    )

    for name, value in metrics.items():

        print(
            f"{name:<12}: {value * 100:.2f}%"
        )

    # 혼동행렬

    '''
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )'''

    matrix  = plot_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred,
        model_name="Mutual Information",
        output_dir=OUTPUT_DIR
    )

    tn, fp, fn, tp = matrix.ravel()

    confusion_table = pd.DataFrame(

        matrix,

        index=[
            "Actual Normal (0)",
            "Actual Defect (1)"
        ],

        columns=[
            "Predicted Normal (0)",
            "Predicted Defect (1)"
        ]
    )

    print(
        "\n=== 혼동행렬 ==="
    )

    print(
        confusion_table.to_string()
    )

    print(
        f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )

    # 성능 지표 저장

    pd.DataFrame(
        [metrics],
        index=[MODEL_NAME]
    ).to_csv(

        OUTPUT_DIR / "test_metrics.csv",

        index_label="Model",

        encoding="utf-8-sig"
    )

    # 혼동행렬 저장

    confusion_table.to_csv(

        OUTPUT_DIR / "confusion_matrix.csv",

        encoding="utf-8-sig"
    )

    # 예측 결과 저장

    predictions = pd.DataFrame({

        "source_row": X_test.index,

        "actual": y_test.to_numpy(),

        "predicted": y_pred,

        "decision_score": decision_scores

    })

    predictions["correct"] = (

        predictions["actual"]
        == predictions["predicted"]
    )

    predictions.sort_values(
        "source_row"
    ).to_csv(

        OUTPUT_DIR / "test_predictions.csv",

        index=False,

        encoding="utf-8-sig"
    )

    return metrics


# ============================================================
# 8. 특징 선택 결과 저장
# ============================================================

def save_feature_report(model):

    preprocess = model.named_steps[
        "preprocess"
    ]

    print(
        "\n=== 특징 선택 결과 ==="
    )

    print(
        f"원본 특징 수: "
        f"{preprocess.n_features_in_}"
    )

    print(
        f"결측치 필터 후: "
        f"{len(preprocess.kept_columns_)}"
    )

    print(
        f"유효 특징 수: "
        f"{len(preprocess.valid_columns_)}"
    )

    print(
        f"최종 선택 특징 수: "
        f"{len(preprocess.selected_columns_)}"
    )

    print(
        "\n=== MI 상위 특징 ==="
    )

    print(
        preprocess.mi_scores_
        .sort_values(ascending=False)
        .head(20)
        .to_string()
    )

    print(
        "\n=== 최종 선택 특징 ==="
    )

    for feature in preprocess.selected_columns_:

        score = preprocess.mi_scores_[feature]

        print(
            f"{feature:<15} "
            f"MI={score:.6f}"
        )

    # 전체 특징 보고서

    preprocess.feature_report_.to_csv(

        OUTPUT_DIR
        / "mi_feature_selection_report.csv",

        encoding="utf-8-sig"
    )

    # 최종 선택 특징 저장

    pd.DataFrame({

        "feature": preprocess.selected_columns_,

        "MI": [
            preprocess.mi_scores_[feature]
            for feature in preprocess.selected_columns_
        ]

    }).to_csv(

        OUTPUT_DIR
        / "selected_features.csv",

        index=False,

        encoding="utf-8-sig"
    )


# ============================================================
# 9. 설정 저장
# ============================================================

def save_experiment_config(
    model,
    search
):

    config = {

        "model": MODEL_NAME,

        "dataset": "SECOM",

        "data_split": {

            "test_size": TEST_SIZE,

            "random_state": RANDOM_STATE,

            "stratify": True
        },

        "preprocessing": {

            "missing_count_threshold": (
                MISSING_COUNT_THRESHOLD
            ),

            "feature_selection": (
                "Mutual Information"
            ),

            "mi_top_k_candidates": MI_TOP_K,

            "mi_n_neighbors_candidates": (
                MI_N_NEIGHBORS
            ),

            "imputation": (
                "training feature mean"
            )
        },

        "pipeline_order": [

            "Mutual Information",

            "ADASYN",

            "MaxAbsScaler",

            "RBF SVM"
        ],

        "grid_search": {

            "cv": N_SPLITS,

            "optimization_metric": "GM",

            "best_score": float(
                search.best_score_
            ),

            "best_parameters": {

                key: (
                    value
                    if not isinstance(value, np.generic)
                    else value.item()
                )

                for key, value
                in search.best_params_.items()
            }
        },

        "selected_features": (
            model.named_steps[
                "preprocess"
            ].selected_columns_
        ),

        "library_versions": {

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "scikit-learn": sklearn.__version__,

            "imbalanced-learn": imblearn.__version__
        }
    }

    with open(

        OUTPUT_DIR
        / "experiment_config.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# 10. Main
# ============================================================

def main():

    print(
        "================================================"
    )

    print(
        " SECOM: Mutual Information + ADASYN + SVM"
    )

    print(
        "================================================"
    )

    # --------------------------------------------------------
    # 데이터 로드
    # --------------------------------------------------------

    X, y = load_secom(
        DATA_DIR
    )

    print(
        f"\n원본 데이터 크기: {X.shape}"
    )

    print_distribution(
        "전체 데이터",
        y
    )

    # --------------------------------------------------------
    # Train / Test 분할
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(

            X,

            y,

            test_size=TEST_SIZE,

            stratify=y,

            random_state=RANDOM_STATE
        )
    )

    print_distribution(
        "학습 데이터",
        y_train
    )

    print_distribution(
        "테스트 데이터",
        y_test
    )

    # ADASYN 이웃 수 확인

    if (
        y_train.value_counts().min()
        <= max(ADASYN_N_NEIGHBORS)
    ):

        raise ValueError(
            "학습 데이터의 소수 클래스가 "
            "ADASYN 이웃 수보다 부족합니다."
        )

    # --------------------------------------------------------
    # 데이터 분할 기록
    # --------------------------------------------------------

    split_df = pd.DataFrame({

        "source_row": X.index,

        "label": y.to_numpy(),

        "split": np.where(

            X.index.isin(X_train.index),

            "train",

            "test"
        )
    })

    split_df.to_csv(

        OUTPUT_DIR / "data_split.csv",

        index=False,

        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # GridSearchCV
    # --------------------------------------------------------

    model, search = optimize_svm_mi(

        X_train,

        y_train
    )

    # --------------------------------------------------------
    # 특징 선택 결과
    # --------------------------------------------------------

    save_feature_report(
        model
    )

    # --------------------------------------------------------
    # 최종 테스트 평가
    # --------------------------------------------------------

    metrics = evaluate_model(

        model,

        X_test,

        y_test
    )

    # --------------------------------------------------------
    # 실험 설정 저장
    # --------------------------------------------------------

    save_experiment_config(

        model,

        search
    )

    # --------------------------------------------------------
    # 최종 결과
    # --------------------------------------------------------

    print(
        "\n================================================"
    )

    print(
        " 실험 완료"
    )

    print(
        "================================================"
    )

    print(
        f"\n최종 Test GM: "
        f"{metrics['GM'] * 100:.2f}%"
    )

    print(
        f"최종 Test F1: "
        f"{metrics['F1'] * 100:.2f}%"
    )

    print(
        f"\n결과 저장 위치:"
        f"\n{OUTPUT_DIR}"
    )


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":

    main()
