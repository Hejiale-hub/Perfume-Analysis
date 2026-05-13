"""
分析模块
========

每个公开函数完成一个分析维度，返回 ``(summary_df, figure)`` 或纯结果，
图表保存到 ``output/figures/``，汇总表保存到 ``output/tables/``。

分析维度
--------
1. 数据概览与清洗摘要        : ``overview_section``
2. 价格分布与价位段          : ``price_distribution``
3. 销量分布（长尾 + 头部）    : ``sold_distribution``
4. 品牌排名（GMV / 销量）     : ``brand_ranking``
5. 香水类型构成              : ``type_composition``
6. 价格-销量关系             : ``price_vs_sold``
7. 男女对比                  : ``gender_comparison``
8. 地理分布                  : ``geographic_analysis``
9. 库存健康度（售罄率）       : ``sellthrough_analysis``
10. 容量与每毫升单价          : ``volume_economics``
11. 标题关键词（词云）        : ``title_keywords``
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data_loader import PROJECT_ROOT
from .visualization import GENDER_PALETTE, save_fig

TABLE_DIR = PROJECT_ROOT / "output" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def _save_table(df: pd.DataFrame, name: str) -> Path:
    out = TABLE_DIR / f"{name}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return out


# ---------------------------------------------------------------------------
# 1. 数据概览
# ---------------------------------------------------------------------------
def overview_section(df: pd.DataFrame) -> pd.DataFrame:
    """按性别给出关键统计量。"""
    g = df.groupby("gender")
    summary = pd.DataFrame(
        {
            "商品数(条)": g.size(),
            "唯一品牌数": g["brand_clean"].nunique(),
            "平均售价($)": g["price"].mean().round(2),
            "售价中位数($)": g["price"].median().round(2),
            "平均销量(件)": g["sold"].mean().round(1),
            "销量中位数(件)": g["sold"].median(),
            "估算总GMV($)": g["revenue_est"].sum().round(0),
        }
    ).reset_index()
    _save_table(summary, "01_overview_by_gender")
    return summary


# ---------------------------------------------------------------------------
# 2. 价格分布
# ---------------------------------------------------------------------------
def price_distribution(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """价格直方图 + 箱线图 + 价位段构成。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) 直方图（截断到 99 分位，去掉极端值视觉干扰）
    upper = df["price"].quantile(0.99)
    for g, sub in df.groupby("gender"):
        axes[0].hist(
            sub["price"].clip(upper=upper),
            bins=40,
            alpha=0.55,
            label=g,
            color=GENDER_PALETTE[g],
            edgecolor="white",
        )
    axes[0].set_title("售价分布 (截断至 99 分位)")
    axes[0].set_xlabel("价格 (USD)")
    axes[0].set_ylabel("商品数")
    axes[0].legend()

    # (b) 箱线图（对数轴更能看出男女差异）
    sns.boxplot(
        data=df,
        x="gender",
        y="price",
        hue="gender",
        palette=GENDER_PALETTE,
        ax=axes[1],
        showfliers=False,
        legend=False,
    )
    axes[1].set_yscale("log")
    axes[1].set_title("售价箱线图 (对数轴)")
    axes[1].set_ylabel("价格 (USD, log)")
    axes[1].set_xlabel("")

    # (c) 价位段构成
    band_share = (
        df.groupby(["gender", "price_band"], observed=True).size().unstack("price_band")
    )
    band_share = band_share.div(band_share.sum(axis=1), axis=0) * 100
    band_share.plot(kind="bar", stacked=True, ax=axes[2], colormap="viridis", width=0.6)
    axes[2].set_title("各价位段占比 (%)")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("占比 (%)")
    axes[2].legend(title="价位段", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    for c in axes[2].containers:
        axes[2].bar_label(c, fmt="%.0f", label_type="center", fontsize=8, color="white")
    axes[2].tick_params(axis="x", rotation=0)

    fig.suptitle("价格维度分析", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "02_price_distribution")

    summary = (
        df.groupby(["gender", "price_band"], observed=True)
        .agg(商品数=("price", "size"), 平均销量=("sold", "mean"), 总GMV=("revenue_est", "sum"))
        .round(2)
        .reset_index()
    )
    _save_table(summary, "02_price_band_summary")
    return summary, fig


# ---------------------------------------------------------------------------
# 3. 销量分布（长尾）
# ---------------------------------------------------------------------------
def sold_distribution(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """销量极不均衡——验证"长尾/80-20"现象。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    valid = df.dropna(subset=["sold"]).copy()

    # (a) 对数销量分布
    for g, sub in valid.groupby("gender"):
        axes[0].hist(
            np.log10(sub["sold"].clip(lower=1)),
            bins=40,
            alpha=0.55,
            label=g,
            color=GENDER_PALETTE[g],
            edgecolor="white",
        )
    axes[0].set_title("销量分布 (log10 件数)")
    axes[0].set_xlabel("log10(已售件数)")
    axes[0].set_ylabel("商品数")
    axes[0].legend()

    # (b) 销量帕累托：前 X% 商品贡献了多少销量
    ax = axes[1]
    for g, sub in valid.groupby("gender"):
        s = sub["sold"].sort_values(ascending=False).reset_index(drop=True)
        cum = s.cumsum() / s.sum() * 100
        x = (np.arange(1, len(s) + 1) / len(s)) * 100
        ax.plot(x, cum, label=g, color=GENDER_PALETTE[g], linewidth=2)
    ax.axhline(80, color="grey", linestyle="--", linewidth=1)
    ax.axvline(20, color="grey", linestyle="--", linewidth=1)
    ax.text(21, 5, "20% 商品线", color="grey", fontsize=9)
    ax.text(1, 82, "80% 销量线", color="grey", fontsize=9)
    ax.set_title("销量帕累托累计曲线")
    ax.set_xlabel("商品累计占比 (%, 从畅销→滞销)")
    ax.set_ylabel("销量累计占比 (%)")
    ax.legend()

    fig.suptitle("销量分布与集中度", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "03_sold_distribution")

    # 计算前 20% 商品销量占比
    rows = []
    for g, sub in valid.groupby("gender"):
        s = sub["sold"].sort_values(ascending=False).reset_index(drop=True)
        top20 = s.iloc[: max(int(len(s) * 0.2), 1)].sum()
        rows.append({"gender": g, "top20%销量占比(%)": round(top20 / s.sum() * 100, 1)})
    summary = pd.DataFrame(rows)
    _save_table(summary, "03_sold_concentration")
    return summary, fig


# ---------------------------------------------------------------------------
# 4. 品牌排名
# ---------------------------------------------------------------------------
def brand_ranking(df: pd.DataFrame, top_n: int = 15) -> tuple[pd.DataFrame, plt.Figure]:
    """按估算 GMV 排前 N 的品牌；并对比上架数 vs 销量贡献。"""
    grp = (
        df.groupby(["gender", "brand_clean"])
        .agg(
            listings=("price", "size"),
            total_sold=("sold", "sum"),
            gmv=("revenue_est", "sum"),
            avg_price=("price", "mean"),
        )
        .reset_index()
    )
    # 排除 "Unbranded"（占位品牌）以使品牌排行更有意义
    grp = grp[grp["brand_clean"] != "Unbranded"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, gender in zip(axes, ["Men", "Women"]):
        sub = (
            grp[grp["gender"] == gender]
            .sort_values("gmv", ascending=False)
            .head(top_n)
            .iloc[::-1]
        )
        ax.barh(sub["brand_clean"], sub["gmv"] / 1000, color=GENDER_PALETTE[gender], alpha=0.85)
        for y, (v, sold) in enumerate(zip(sub["gmv"] / 1000, sub["total_sold"])):
            ax.text(v, y, f" ${v:,.0f}K | {int(sold):,} 件", va="center", fontsize=8)
        ax.set_title(f"{gender} - Top {top_n} 品牌按估算 GMV")
        ax.set_xlabel("估算 GMV (千美元)")

    fig.suptitle("品牌销售排行榜", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "04_brand_ranking")

    top = grp.sort_values(["gender", "gmv"], ascending=[True, False]).groupby("gender").head(top_n)
    _save_table(top.round(2), "04_brand_top15")
    return top, fig


# ---------------------------------------------------------------------------
# 5. 类型构成
# ---------------------------------------------------------------------------
def type_composition(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """香水类型上架占比 + 销量占比。"""
    agg = (
        df.groupby(["gender", "type_clean"])
        .agg(listings=("price", "size"), total_sold=("sold", "sum"), gmv=("revenue_est", "sum"))
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(
        axes,
        ["listings", "total_sold"],
        ["上架商品数构成", "销量构成"],
    ):
        pivot = agg.pivot(index="gender", columns="type_clean", values=metric).fillna(0)
        pivot = pivot.div(pivot.sum(axis=1), axis=0) * 100
        pivot.plot(kind="bar", stacked=True, ax=ax, colormap="tab20c", width=0.55)
        ax.set_title(title + " (%)")
        ax.set_ylabel("占比 (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="类型", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    fig.suptitle("香水类型构成（上架 vs 销量）", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "05_type_composition")

    _save_table(agg.round(2), "05_type_composition")
    return agg, fig


# ---------------------------------------------------------------------------
# 6. 价格 vs 销量
# ---------------------------------------------------------------------------
def price_vs_sold(df: pd.DataFrame) -> tuple[dict, plt.Figure]:
    """log-log 散点 + 相关系数 + 各价位段平均销量。"""
    valid = df.dropna(subset=["sold"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 散点 log-log
    for g, sub in valid.groupby("gender"):
        axes[0].scatter(
            sub["price"], sub["sold"].clip(lower=1),
            color=GENDER_PALETTE[g], alpha=0.45, s=18, label=g, edgecolor="none",
        )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("价格 (USD, log)")
    axes[0].set_ylabel("已售件数 (log)")
    axes[0].set_title("价格 vs 销量 (log-log)")
    axes[0].legend()

    # 计算 Pearson / Spearman（对数空间）
    corr = {}
    for g, sub in valid.groupby("gender"):
        log_p = np.log10(sub["price"])
        log_s = np.log10(sub["sold"].clip(lower=1))
        corr[g] = {
            "pearson_log": round(np.corrcoef(log_p, log_s)[0, 1], 3),
            "spearman": round(sub["price"].corr(sub["sold"], method="spearman"), 3),
        }

    # (b) 各价位段平均销量条形
    band = (
        valid.groupby(["gender", "price_band"], observed=True)["sold"]
        .mean()
        .reset_index()
    )
    sns.barplot(data=band, x="price_band", y="sold", hue="gender",
                palette=GENDER_PALETTE, ax=axes[1])
    axes[1].set_title("不同价位段的平均销量")
    axes[1].set_xlabel("价位段")
    axes[1].set_ylabel("平均销量 (件)")
    axes[1].legend(title="")

    fig.suptitle("价格与销量的关系", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_price_vs_sold")
    _save_table(pd.DataFrame(corr).T.reset_index(names="gender"), "06_price_sold_corr")
    return corr, fig


# ---------------------------------------------------------------------------
# 7. 男女对比
# ---------------------------------------------------------------------------
def gender_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """关键指标的同维度对比 + 共同高产品牌。

    四个指标量纲差异巨大（46 vs 25809），所以拆成 4 个独立小子图分别绘制，
    每个子图自适应纵轴，避免一根 GMV 柱把其它柱"压平"。
    """
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.4], hspace=0.55, wspace=0.45)

    metrics = pd.DataFrame(
        {
            "平均售价 ($)": df.groupby("gender")["price"].mean(),
            "平均销量 (件)": df.groupby("gender")["sold"].mean(),
            "中位销量 (件)": df.groupby("gender")["sold"].median(),
            "估算总 GMV (千$)": df.groupby("gender")["revenue_est"].sum() / 1000,
        }
    ).round(1)

    # 上排：四个独立小图，每个自适应 y 轴
    for i, col in enumerate(metrics.columns):
        ax = fig.add_subplot(gs[0, i])
        vals = metrics[col]
        bars = ax.bar(
            vals.index,
            vals.values,
            color=[GENDER_PALETTE[g] for g in vals.index],
            width=0.55,
        )
        ax.set_title(col, fontsize=11)
        ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("")
        ax.set_ylim(0, vals.max() * 1.18)

    # 下排：男女均覆盖的 Top 品牌 GMV 对比（独占整行）
    ax_b = fig.add_subplot(gs[1, :])
    grp = df.groupby(["gender", "brand_clean"])["revenue_est"].sum().reset_index()
    grp = grp[grp["brand_clean"] != "Unbranded"]
    pivot = grp.pivot(index="brand_clean", columns="gender", values="revenue_est").dropna()
    pivot["total"] = pivot.sum(axis=1)
    top_overlap = (
        pivot.sort_values("total", ascending=False).head(12)[["Men", "Women"]] / 1000
    )
    top_overlap.plot(
        kind="barh",
        ax=ax_b,
        color=[GENDER_PALETTE["Men"], GENDER_PALETTE["Women"]],
        width=0.78,
    )
    ax_b.set_title("男女线均覆盖的 Top 12 品牌 GMV 对比", fontsize=12)
    ax_b.set_xlabel("估算 GMV (千美元)")
    ax_b.set_ylabel("")
    ax_b.invert_yaxis()
    ax_b.legend(title="")
    for c in ax_b.containers:
        ax_b.bar_label(c, fmt="$%.0fK", fontsize=8, padding=2)

    fig.suptitle("男士 / 女士业务对比", fontsize=14, fontweight="bold")
    save_fig(fig, "07_gender_comparison")
    _save_table(metrics.reset_index(), "07_gender_metrics")
    return metrics, fig


# ---------------------------------------------------------------------------
# 8. 地理分析
# ---------------------------------------------------------------------------
def geographic_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """国家发货占比 + 美国州 GMV Top10。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 国家 Top 10 by 上架数
    top_country = (
        df.groupby("country").size().sort_values(ascending=False).head(10).iloc[::-1]
    )
    axes[0].barh(top_country.index, top_country.values, color="#4C72B0")
    axes[0].set_title("发货国家 Top 10 (按上架数)")
    axes[0].set_xlabel("上架商品数")
    for y, v in enumerate(top_country.values):
        axes[0].text(v, y, f" {v}", va="center", fontsize=8)

    # (b) 美国州 Top 10 by GMV
    us = df[df["country"] == "United States"]
    top_state = (
        us.groupby("region")["revenue_est"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .iloc[::-1]
        / 1000
    )
    axes[1].barh(top_state.index, top_state.values, color="#55A868")
    axes[1].set_title("美国州 Top 10 (按估算 GMV)")
    axes[1].set_xlabel("估算 GMV (千美元)")
    for y, v in enumerate(top_state.values):
        axes[1].text(v, y, f" ${v:,.0f}K", va="center", fontsize=8)

    fig.suptitle("地理分布", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "08_geography")

    summary = pd.concat(
        [
            top_country.rename("listings").reset_index().assign(metric="country_listings"),
            top_state.rename("gmv_k").reset_index().assign(metric="us_state_gmv_k"),
        ],
        ignore_index=True,
    )
    _save_table(summary, "08_geography")
    return summary, fig


# ---------------------------------------------------------------------------
# 9. 售罄率（库存健康度）
# ---------------------------------------------------------------------------
def sellthrough_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """sell-through = sold / (sold + available)。
    数值越高说明这条 listing 的"动销效率"越强。
    """
    valid = df.dropna(subset=["sell_through"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 整体分布
    for g, sub in valid.groupby("gender"):
        axes[0].hist(
            sub["sell_through"], bins=30, alpha=0.55,
            color=GENDER_PALETTE[g], label=g, edgecolor="white",
        )
    axes[0].set_title("售罄率 (sell-through) 分布")
    axes[0].set_xlabel("sold / (sold + available)")
    axes[0].set_ylabel("商品数")
    axes[0].legend()

    # (b) 售罄率 vs 价位段
    sns.boxplot(
        data=valid, x="price_band", y="sell_through", hue="gender",
        palette=GENDER_PALETTE, ax=axes[1], showfliers=False,
    )
    axes[1].set_title("不同价位段的售罄率")
    axes[1].set_xlabel("价位段")
    axes[1].set_ylabel("售罄率")
    axes[1].legend(title="")

    fig.suptitle("库存健康度分析", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "09_sellthrough")

    summary = (
        valid.groupby(["gender", "price_band"], observed=True)["sell_through"]
        .agg(["mean", "median", "count"])
        .round(3)
        .reset_index()
    )
    _save_table(summary, "09_sellthrough")
    return summary, fig


# ---------------------------------------------------------------------------
# 10. 容量 & 每毫升单价
# ---------------------------------------------------------------------------
def volume_economics(df: pd.DataFrame) -> tuple[pd.DataFrame, plt.Figure]:
    """从标题里抽取容量，看主流规格 + 每毫升单价分布。"""
    valid = df.dropna(subset=["volume_ml", "price_per_ml"]).copy()
    valid = valid[(valid["volume_ml"] <= 300) & (valid["price_per_ml"] < 10)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 主流容量
    vol_top = valid["volume_ml"].round().value_counts().head(10).sort_index()
    axes[0].bar(vol_top.index.astype(int).astype(str), vol_top.values, color="#8172B3")
    axes[0].set_title("Top 10 主流容量 (ml)")
    axes[0].set_xlabel("容量 (ml)")
    axes[0].set_ylabel("商品数")
    for i, v in enumerate(vol_top.values):
        axes[0].text(i, v, f"{v}", ha="center", va="bottom", fontsize=8)

    # (b) 每毫升单价分布
    sns.violinplot(
        data=valid, x="gender", y="price_per_ml", hue="gender",
        palette=GENDER_PALETTE, ax=axes[1], legend=False, inner="quartile",
    )
    axes[1].set_title("每毫升单价分布 ($/ml)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("USD per ml")

    fig.suptitle("容量与定价效率", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "10_volume_economics")

    summary = pd.DataFrame(
        {
            "median_volume_ml": valid.groupby("gender")["volume_ml"].median(),
            "median_price_per_ml": valid.groupby("gender")["price_per_ml"].median().round(3),
        }
    ).reset_index()
    _save_table(summary, "10_volume_economics")
    return summary, fig


# ---------------------------------------------------------------------------
# 11. 标题关键词词云
# ---------------------------------------------------------------------------
_STOPWORDS = set("""
for the and oz ml men women new in box by spray edt edp eau de parfum toilette cologne
sealed of fl with size from authentic brand original 100 ea perfume fragrance free ship
""".split())


def title_keywords(df: pd.DataFrame) -> plt.Figure:
    """标题词云——直观看到卖家最常打的"卖点词"。"""
    from wordcloud import WordCloud

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, gender in zip(axes, ["Men", "Women"]):
        text = " ".join(df[df["gender"] == gender]["title"].dropna().astype(str)).lower()
        # 只保留字母
        import re

        tokens = [t for t in re.findall(r"[a-z]{3,}", text) if t not in _STOPWORDS]
        wc = WordCloud(
            width=900,
            height=500,
            background_color="white",
            colormap="viridis" if gender == "Men" else "magma",
            max_words=80,
            random_state=42,
        ).generate(" ".join(tokens))
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(f"{gender} 标题关键词", fontsize=12, fontweight="bold")
        ax.axis("off")

    fig.suptitle("标题关键词词云", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "11_wordcloud")
    return fig


# ---------------------------------------------------------------------------
# 便捷入口：一次跑完所有分析
# ---------------------------------------------------------------------------
def run_all(df: pd.DataFrame) -> dict[str, object]:
    """跑完所有分析，返回结果字典。"""
    plt.close("all")
    results: dict[str, object] = {}
    results["overview"] = overview_section(df)
    results["price"] = price_distribution(df)
    results["sold"] = sold_distribution(df)
    results["brand"] = brand_ranking(df)
    results["type"] = type_composition(df)
    results["price_vs_sold"] = price_vs_sold(df)
    results["gender"] = gender_comparison(df)
    results["geo"] = geographic_analysis(df)
    results["sellthrough"] = sellthrough_analysis(df)
    results["volume"] = volume_economics(df)
    results["wordcloud"] = title_keywords(df)
    plt.close("all")
    return results
