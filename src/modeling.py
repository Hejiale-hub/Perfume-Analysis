"""
建模模块
========

包含两个独立模型：

1. **销量预测模型** ``train_sales_model``
   - 目标：log1p(sold) ——长尾正偏，log 变换后更接近正态
   - 模型：``HistGradientBoostingRegressor`` (sklearn 自带 GBDT，支持原生类别 + 缺失)
   - 评估：5-fold CV 的 MAE / RMSE / R² + 留出测试集 + 残差图 + Permutation Importance

2. **自主品牌定价模型** ``train_pricing_model``
   - 目标：price（市场公允价）——给新 SKU 一个建议价格带
   - 模型：三个分位数 GBDT (P25 / P50 / P75) 组合
   - 用途：给定 ``(brand_tier, type, volume, gender, country)`` 输出建议价格区间

设计取舍
--------
- 用 **sklearn 自带的 HistGradientBoosting**（与 LightGBM 性能接近），
  避免引入额外依赖，复现性最强。
- 类别特征通过 `OrdinalEncoder` 编码 → HistGBM 自带的 ``categorical_features`` 走原生分裂。
- 高基数品牌列用 "Top-K + Other" 折叠（K=40），防止过拟合到稀有品牌。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .data_loader import PROJECT_ROOT
from .visualization import GENDER_PALETTE, save_fig

MODEL_DIR = PROJECT_ROOT / "output" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR = PROJECT_ROOT / "output" / "tables"


# ---------------------------------------------------------------------------
# 辅助：构建特征矩阵
# ---------------------------------------------------------------------------
NUM_COLS_SALES = ["price", "available", "volume_ml", "price_per_ml", "recency_days"]
CAT_COLS_SALES = ["brand_top", "type_clean", "gender", "country", "brand_tier"]

NUM_COLS_PRICE = ["volume_ml", "recency_days"]
CAT_COLS_PRICE = ["brand_top", "type_clean", "gender", "country", "brand_tier"]


def _fold_rare_brands(s: pd.Series, top_k: int = 40) -> pd.Series:
    """把出现次数排名 top_k 之外的品牌折叠成 'Other'，降低高基数过拟合。"""
    top = s.value_counts().head(top_k).index
    return s.where(s.isin(top), other="Other")


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def _prepare_modeling_df(df: pd.DataFrame) -> pd.DataFrame:
    """统一构造建模用 DataFrame：补品牌折叠列、过滤目标缺失行。"""
    out = df.copy()
    out["brand_top"] = _fold_rare_brands(out["brand_clean"].fillna("Unbranded"), top_k=40)
    # 字符串化 categorical 字段，避免 OrdinalEncoder 报错
    for c in CAT_COLS_SALES + CAT_COLS_PRICE:
        if c in out.columns:
            out[c] = out[c].astype(str).fillna("Unknown")
    return out


# ===========================================================================
# 1. 销量预测模型
# ===========================================================================
@dataclass
class SalesModelResult:
    pipeline: Pipeline
    cv_metrics: pd.DataFrame
    holdout_metrics: dict
    feature_importance: pd.DataFrame
    eval_fig: plt.Figure
    importance_fig: plt.Figure


def train_sales_model(
    df: pd.DataFrame,
    *,
    random_state: int = 42,
    cv_folds: int = 5,
) -> SalesModelResult:
    """训练销量预测模型 + CV 评估 + 留出集 + 特征重要性。

    目标变量 = ``log1p(sold)``，预测后通过 ``expm1`` 还原。

    Returns
    -------
    SalesModelResult
    """
    work = _prepare_modeling_df(df)
    work = work.dropna(subset=["sold", "price"]).copy()
    work = work[work["sold"] >= 1]
    y_log = np.log1p(work["sold"].values)
    X = work[NUM_COLS_SALES + CAT_COLS_SALES]

    pre = _build_preprocessor(NUM_COLS_SALES, CAT_COLS_SALES)
    pre.set_output(transform="default")

    # 把 cat 在编码后的下标传给 HistGBM 走原生类别分裂
    cat_idx = list(range(len(NUM_COLS_SALES), len(NUM_COLS_SALES) + len(CAT_COLS_SALES)))
    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.1,
        categorical_features=cat_idx,
        random_state=random_state,
    )
    pipe = Pipeline([("pre", pre), ("gbm", model)])

    # ---------- K-Fold CV ----------
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_rows = []
    for fold, (tr, va) in enumerate(kf.split(X), start=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X.iloc[tr], y_log[tr])
        pred_log = pipe.predict(X.iloc[va])
        cv_rows.append(
            {
                "fold": fold,
                "MAE_log": mean_absolute_error(y_log[va], pred_log),
                "RMSE_log": float(np.sqrt(mean_squared_error(y_log[va], pred_log))),
                "R2_log": r2_score(y_log[va], pred_log),
                "MedAE_units": float(
                    np.median(np.abs(np.expm1(pred_log) - np.expm1(y_log[va])))
                ),
            }
        )
    cv_metrics = pd.DataFrame(cv_rows)
    cv_metrics.loc["mean"] = cv_metrics.mean(numeric_only=True)
    cv_metrics.loc["std"] = cv_metrics.std(numeric_only=True)

    # ---------- Hold-out ----------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_log, test_size=0.2, random_state=random_state
    )
    pipe.fit(X_tr, y_tr)
    pred_te_log = pipe.predict(X_te)
    holdout_metrics = {
        "MAE_log": float(mean_absolute_error(y_te, pred_te_log)),
        "RMSE_log": float(np.sqrt(mean_squared_error(y_te, pred_te_log))),
        "R2_log": float(r2_score(y_te, pred_te_log)),
        "MedAE_units": float(np.median(np.abs(np.expm1(pred_te_log) - np.expm1(y_te)))),
    }

    # ---------- Permutation Importance ----------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(
            pipe, X_te, y_te, n_repeats=10, random_state=random_state, n_jobs=-1
        )
    fi = pd.DataFrame(
        {
            "feature": NUM_COLS_SALES + CAT_COLS_SALES,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    # ---------- 图表 ----------
    eval_fig = _plot_sales_eval(y_te, pred_te_log, cv_metrics, holdout_metrics)
    importance_fig = _plot_feature_importance(fi, title="销量预测 - 特征重要性 (Permutation)")

    save_fig(eval_fig, "12_sales_model_eval")
    save_fig(importance_fig, "13_sales_feature_importance")

    # ---------- 持久化 ----------
    joblib.dump(pipe, MODEL_DIR / "sales_predictor.joblib")
    cv_metrics.reset_index(names="fold_or_stat").to_csv(
        TABLE_DIR / "11_sales_cv_metrics.csv", index=False, encoding="utf-8-sig"
    )
    fi.to_csv(TABLE_DIR / "12_sales_feature_importance.csv", index=False, encoding="utf-8-sig")

    return SalesModelResult(
        pipeline=pipe,
        cv_metrics=cv_metrics,
        holdout_metrics=holdout_metrics,
        feature_importance=fi,
        eval_fig=eval_fig,
        importance_fig=importance_fig,
    )


def _plot_sales_eval(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    cv_metrics: pd.DataFrame,
    holdout: dict,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) Predicted vs Actual (log)
    ax = axes[0]
    ax.scatter(y_true_log, y_pred_log, alpha=0.35, s=20, edgecolor="none", color="#2E86AB")
    lims = [min(y_true_log.min(), y_pred_log.min()), max(y_true_log.max(), y_pred_log.max())]
    ax.plot(lims, lims, "--", color="grey", linewidth=1.2)
    ax.set_xlabel("真实 log1p(sold)")
    ax.set_ylabel("预测 log1p(sold)")
    ax.set_title("预测 vs 真实 (log 空间)")
    ax.text(
        0.02, 0.96,
        f"R² = {holdout['R2_log']:.3f}\nMAE = {holdout['MAE_log']:.3f}\nRMSE = {holdout['RMSE_log']:.3f}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="grey"),
    )

    # (b) Residuals histogram
    ax = axes[1]
    resid = y_pred_log - y_true_log
    ax.hist(resid, bins=40, color="#E63946", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_title("残差分布 (log 空间)")
    ax.set_xlabel("预测 - 真实")
    ax.set_ylabel("样本数")

    # (c) CV folds bar
    ax = axes[2]
    fold_only = cv_metrics.loc[~cv_metrics.index.isin(["mean", "std"])]
    ax.bar(
        fold_only["fold"].astype(int).astype(str),
        fold_only["R2_log"],
        color="#55A868",
        alpha=0.85,
    )
    mean_r2 = cv_metrics.loc["mean", "R2_log"]
    ax.axhline(mean_r2, color="black", linestyle="--", linewidth=1)
    ax.text(0.02, 0.95, f"5-fold CV R² mean = {mean_r2:.3f}",
            transform=ax.transAxes, fontsize=9, va="top")
    ax.set_title("5-fold CV R² (log)")
    ax.set_ylabel("R² (log)")
    ax.set_xlabel("fold")

    fig.suptitle("销量预测模型评估", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_feature_importance(fi: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5))
    fi_sorted = fi.sort_values("importance_mean", ascending=True).tail(12)
    ax.barh(
        fi_sorted["feature"],
        fi_sorted["importance_mean"],
        xerr=fi_sorted["importance_std"],
        color="#4C72B0",
        alpha=0.85,
        error_kw=dict(ecolor="grey", capsize=3),
    )
    ax.set_xlabel("Permutation importance (Δ score)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ===========================================================================
# 2. 自主品牌定价模型 (Quantile Regression)
# ===========================================================================
@dataclass
class PricingModelResult:
    models: dict[str, Pipeline]   # {"p25": pipe, "p50": pipe, "p75": pipe}
    metrics: dict
    suggestion_fig: plt.Figure
    sample_suggestions: pd.DataFrame


def _train_one_quantile(
    X: pd.DataFrame, y: np.ndarray, q: float, random_state: int, cat_idx: list[int]
) -> Pipeline:
    pre = _build_preprocessor(NUM_COLS_PRICE, CAT_COLS_PRICE)
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.1,
        categorical_features=cat_idx,
        random_state=random_state,
    )
    pipe = Pipeline([("pre", pre), ("gbm", model)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe


def train_pricing_model(df: pd.DataFrame, *, random_state: int = 42) -> PricingModelResult:
    """训练 3 个分位数模型 (P25/P50/P75)，输出价格带。

    目标：给定 ``(brand_tier, type, volume, gender, country)``，
    在不暴露价格自身的前提下，预测「市场公允价格 + 上下分位」。
    """
    work = _prepare_modeling_df(df)
    work = work.dropna(subset=["price", "volume_ml"]).copy()
    # 排除明显离群（>$300 极少且会推高 P75 噪声）
    work = work[work["price"].between(2, 300)]

    X = work[NUM_COLS_PRICE + CAT_COLS_PRICE]
    y = work["price"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_state)

    cat_idx = list(range(len(NUM_COLS_PRICE), len(NUM_COLS_PRICE) + len(CAT_COLS_PRICE)))
    models = {
        "p25": _train_one_quantile(X_tr, y_tr, 0.25, random_state, cat_idx),
        "p50": _train_one_quantile(X_tr, y_tr, 0.50, random_state, cat_idx),
        "p75": _train_one_quantile(X_tr, y_tr, 0.75, random_state, cat_idx),
    }

    # ---------- 评估 ----------
    p25, p50, p75 = _predict_sorted_quantiles(models, X_te)
    coverage = float(np.mean((y_te >= p25) & (y_te <= p75)))
    metrics = {
        "MAE_P50_USD": float(mean_absolute_error(y_te, p50)),
        "RMSE_P50_USD": float(np.sqrt(mean_squared_error(y_te, p50))),
        "R2_P50": float(r2_score(y_te, p50)),
        "P25_P75_coverage": coverage,  # 理想 0.5
        "n_test": int(len(y_te)),
    }

    # ---------- 持久化 ----------
    for k, m in models.items():
        joblib.dump(m, MODEL_DIR / f"pricing_{k}.joblib")
    pd.DataFrame([metrics]).to_csv(
        TABLE_DIR / "13_pricing_metrics.csv", index=False, encoding="utf-8-sig"
    )

    # ---------- 给出"虚拟新 SKU"建议价 ----------
    suggestions = _sample_pricing_suggestions(models)
    suggestions.to_csv(
        TABLE_DIR / "14_pricing_suggestions.csv", index=False, encoding="utf-8-sig"
    )

    # ---------- 图表 ----------
    suggestion_fig = _plot_pricing_suggestions(suggestions, y_te, p25, p50, p75, metrics)
    save_fig(suggestion_fig, "14_pricing_model")

    return PricingModelResult(
        models=models,
        metrics=metrics,
        suggestion_fig=suggestion_fig,
        sample_suggestions=suggestions,
    )


def _predict_sorted_quantiles(
    models: dict[str, Pipeline], X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三个独立分位数模型可能出现 P25 > P50 > P75 的「分位数交叉」，
    这里做行级排序，强制单调，避免后续业务逻辑混乱。"""
    p25 = models["p25"].predict(X)
    p50 = models["p50"].predict(X)
    p75 = models["p75"].predict(X)
    stacked = np.sort(np.vstack([p25, p50, p75]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def suggest_price(
    models: dict[str, Pipeline],
    *,
    brand_tier: str,
    type_clean: str,
    gender: str,
    volume_ml: float,
    country: str = "United States",
    brand_top: str = "Other",
    recency_days: float = 0.0,
) -> dict[str, float]:
    """给一个虚拟 SKU 输出建议价 P25 / P50 / P75（强制单调）。

    Notes
    -----
    若是「自主品牌新品」，``brand_top`` 一般设为 ``"Other"``，``brand_tier`` 表达定位。
    """
    feat = pd.DataFrame(
        [
            {
                "volume_ml": volume_ml,
                "recency_days": recency_days,
                "brand_top": brand_top,
                "type_clean": type_clean,
                "gender": gender,
                "country": country,
                "brand_tier": brand_tier,
            }
        ]
    )
    p25, p50, p75 = _predict_sorted_quantiles(models, feat)
    return {"p25": float(p25[0]), "p50": float(p50[0]), "p75": float(p75[0])}


def _sample_pricing_suggestions(models: dict[str, Pipeline]) -> pd.DataFrame:
    """枚举常见自主品牌新品配置 → 输出建议价区间。"""
    rows = []
    tiers = ["Budget", "Mass", "Premium", "Luxury"]
    types = ["Eau de Toilette", "Eau de Parfum", "Eau de Cologne"]
    volumes = [50, 100]
    genders = ["Men", "Women"]
    for tier in tiers:
        for t in types:
            for v in volumes:
                for g in genders:
                    p = suggest_price(
                        models,
                        brand_tier=tier,
                        type_clean=t,
                        gender=g,
                        volume_ml=v,
                    )
                    rows.append(
                        {
                            "brand_tier": tier,
                            "type": t,
                            "volume_ml": v,
                            "gender": g,
                            "suggest_P25": round(p["p25"], 2),
                            "suggest_P50": round(p["p50"], 2),
                            "suggest_P75": round(p["p75"], 2),
                            "suggest_range": f"${round(p['p25'],1)} ~ ${round(p['p75'],1)}",
                        }
                    )
    return pd.DataFrame(rows)


def _plot_pricing_suggestions(
    suggestions: pd.DataFrame,
    y_te: np.ndarray,
    p25: np.ndarray,
    p50: np.ndarray,
    p75: np.ndarray,
    metrics: dict,
) -> plt.Figure:
    """两面板：左 = 模型校准度（实际价 vs P50 + P25/P75 区间命中），右 = 建议价格带。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # ---------- (a) 校准散点：P50 预测 vs 真实价 + 区间覆盖率 ----------
    ax = axes[0]
    ax.scatter(y_te, p50, alpha=0.35, s=18, edgecolor="none", color="#2E86AB", label="P50 预测")
    lims = [0, float(max(y_te.max(), p75.max())) * 1.05]
    ax.plot(lims, lims, "--", color="grey", linewidth=1.2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("真实价格 (USD)")
    ax.set_ylabel("P50 预测价 (USD)")
    ax.set_title("定价模型 P50 校准度 (Test Set)")
    ax.text(
        0.02, 0.96,
        (
            f"R² (P50) = {metrics['R2_P50']:.3f}\n"
            f"MAE (P50) = ${metrics['MAE_P50_USD']:.2f}\n"
            f"P25-P75 区间命中率 = {metrics['P25_P75_coverage']*100:.1f}%\n"
            f"(理想 50%)"
        ),
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="grey"),
    )

    # ---------- (b) 100ml EDP 建议价格带（按 tier × gender） ----------
    ax = axes[1]
    pivot = suggestions[
        (suggestions["volume_ml"] == 100) & (suggestions["type"] == "Eau de Parfum")
    ].copy()
    # 排成 8 类 (4 tier x 2 gender)
    pivot["group"] = pivot["brand_tier"].astype(str) + " · " + pivot["gender"]
    pivot = pivot.sort_values(["brand_tier", "gender"])
    colors = [GENDER_PALETTE[g] for g in pivot["gender"]]
    y_pos = np.arange(len(pivot))
    ax.barh(
        y_pos,
        pivot["suggest_P75"] - pivot["suggest_P25"],
        left=pivot["suggest_P25"],
        color=colors,
        alpha=0.55,
        edgecolor="white",
    )
    ax.scatter(pivot["suggest_P50"], y_pos, color="black", zorder=3, s=35, marker="D", label="P50")
    for i, row in enumerate(pivot.itertuples()):
        ax.text(
            row.suggest_P75 + 1,
            i,
            f"${row.suggest_P25:.0f}-${row.suggest_P75:.0f} (中位 ${row.suggest_P50:.0f})",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pivot["group"])
    ax.set_xlabel("建议价格 (USD)")
    ax.set_title("100 ml EDP 新品建议定价区间 (按 brand_tier × gender)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("自主品牌定价模型", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


__all__ = [
    "train_sales_model",
    "train_pricing_model",
    "suggest_price",
    "SalesModelResult",
    "PricingModelResult",
]
