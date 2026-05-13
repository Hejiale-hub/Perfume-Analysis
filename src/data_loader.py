"""
数据加载、清洗与特征工程模块
================================

负责把原始 eBay CSV 数据转换为可分析的"分析层"（analytic-ready）DataFrame。

设计要点
--------
1. **可复现**：所有清洗规则集中在本模块，便于审计。
2. **不丢失原始字段**：清洗后保留 ``price``、``sold`` 等原列，新增 ``*_clean``、
   特征列以便对比，方便回溯。
3. **保守缺失值处理**：对核心分析列 ``price`` / ``sold`` 仅做必要的缺失剔除；
   对辅助列（``available`` / ``lastUpdated``）采用 NaN 保留策略，由下游函数决定
   是否过滤。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. 路径常量
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MEN_CSV = DATA_DIR / "ebay_mens_perfume.csv"
WOMEN_CSV = DATA_DIR / "ebay_womens_perfume.csv"


# ---------------------------------------------------------------------------
# 2. 香水类型归一化映射
# ---------------------------------------------------------------------------
# eBay 卖家在 type 字段填写极不规范（大小写、拼写、复数都存在），
# 这里把高频写法映射到 5 个主类别 + Other。
_TYPE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\beau\s*de\s*parfum\b|\bedp\b|\bextrait\b|^parfum$", re.I), "Eau de Parfum"),
    (re.compile(r"\beau\s*de\s*toilette\b|\bedt\b", re.I), "Eau de Toilette"),
    (re.compile(r"\beau\s*de\s*cologne\b|\bcologne\b", re.I), "Eau de Cologne"),
    (re.compile(r"\bgift\s*set\b|\bset\b", re.I), "Gift Set"),
    (re.compile(r"\bmist\b|\bbody\s*spray\b|\bsplash\b|\bspray\b", re.I), "Body Mist/Spray"),
]


def normalize_type(raw: Optional[str]) -> str:
    """将 ``type`` 字段映射到 6 个主类别。"""
    if not isinstance(raw, str) or not raw.strip() or raw.strip() == "/":
        return "Unknown"
    for pattern, label in _TYPE_RULES:
        if pattern.search(raw):
            return label
    return "Other"


# ---------------------------------------------------------------------------
# 3. itemLocation 解析
# ---------------------------------------------------------------------------
# 大多数取值形如 "City, State/Region, Country"，末尾即国家。
# 少量样本国家位置错乱（如 "USA, New Jersey, Hong Kong"），统一以最后一段为国家。
def parse_location(loc: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """返回 (国家, 美国州简称或地区)。"""
    if not isinstance(loc, str) or not loc.strip():
        return None, None
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    if not parts:
        return None, None
    country = parts[-1]
    region = parts[-2] if len(parts) >= 2 else None
    # 部分卖家写 "USA"/"Estados Unidos" 而非 "United States"，统一别名
    country = {
        "USA": "United States",
        "U.S.A.": "United States",
        "Estados Unidos": "United States",
        "United States Of America": "United States",
    }.get(country, country)
    return country, region


# ---------------------------------------------------------------------------
# 4. 容量解析（从标题里提取 oz/ml）
# ---------------------------------------------------------------------------
_OZ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fl\s*\.?\s*)?oz\b", re.I)
_ML_RE = re.compile(r"(\d{2,4})\s*ml\b", re.I)


def parse_volume_ml(title: str) -> Optional[float]:
    """从商品标题里抽取容量（毫升）。优先取 ml；否则按 1 oz ≈ 29.5735 ml 换算。"""
    if not isinstance(title, str):
        return None
    ml_match = _ML_RE.search(title)
    if ml_match:
        try:
            ml = float(ml_match.group(1))
            if 5 <= ml <= 1000:
                return ml
        except ValueError:
            pass
    oz_match = _OZ_RE.search(title)
    if oz_match:
        try:
            oz = float(oz_match.group(1))
            if 0.1 <= oz <= 20:
                return round(oz * 29.5735, 2)
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------------------
# 5. 主加载函数
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CleanReport:
    """记录每个数据集的清洗结果，用于报告。"""

    name: str
    raw_rows: int
    rows_after_clean: int
    missing_brand: int
    missing_type: int
    missing_sold: int
    missing_available: int
    missing_lastUpdated: int


def _load_one(path: Path, gender: str) -> tuple[pd.DataFrame, CleanReport]:
    df = pd.read_csv(path)
    raw_rows = len(df)

    missing_report = dict(
        missing_brand=int(df["brand"].isna().sum()),
        missing_type=int(df["type"].isna().sum()),
        missing_sold=int(df["sold"].isna().sum()),
        missing_available=int(df["available"].isna().sum()),
        missing_lastUpdated=int(df["lastUpdated"].isna().sum()),
    )

    # 5.1 基础列规整
    df["gender"] = gender
    # 品牌归一化：去前后空格、Title case、合并"D&G/DG"等异写
    brand_raw = df["brand"].fillna("Unbranded").astype(str).str.strip().str.title()
    # 同一品牌不同写法合并：去掉空格周围 & 两侧空格 / 多空格
    brand_raw = brand_raw.str.replace(r"\s*&\s*", "&", regex=True).str.replace(
        r"\s+", " ", regex=True
    )
    # 手工别名映射（常见的同一品牌不同写法）
    BRAND_ALIASES = {
        "Dolce&Gabbana": "Dolce & Gabbana",
        "Dolce & Gabbana": "Dolce & Gabbana",
        "Estée Lauder": "Estee Lauder",
        "Estee Lauder": "Estee Lauder",
        "Yves Saint Laurent": "Yves Saint Laurent",
        "Ysl": "Yves Saint Laurent",
        "Y.S.L.": "Yves Saint Laurent",
        "Christian Dior": "Dior",
        "Dior": "Dior",
        "Carolina Herrera": "Carolina Herrera",
        "Jean Paul Gaultier": "Jean Paul Gaultier",
        "Hugo Boss": "Hugo Boss",
        "Hogo Boss": "Hugo Boss",
    }
    df["brand_clean"] = brand_raw.map(lambda x: BRAND_ALIASES.get(x, x))
    # "占位"品牌归到 Unbranded
    placeholder = {"As Show", "As Shown", "As Showed", "Unbranded", "/", "", "Nan"}
    df.loc[df["brand_clean"].isin(placeholder), "brand_clean"] = "Unbranded"

    df["type_clean"] = df["type"].apply(normalize_type)

    # 5.2 时间字段：eBay 时间带 PDT/PST 时区缩写，pandas 无法直接识别，
    #     先剥离时区再以 naive datetime 解析。
    df["lastUpdated_dt"] = pd.to_datetime(
        df["lastUpdated"].astype(str).str.replace(r"\s*P[SD]T\s*$", "", regex=True),
        errors="coerce",
        format="%b %d, %Y %H:%M:%S",
    )

    # 5.3 位置解析
    loc_parsed = df["itemLocation"].apply(parse_location)
    df["country"] = loc_parsed.apply(lambda x: x[0])
    df["region"] = loc_parsed.apply(lambda x: x[1])

    # 5.4 容量
    df["volume_ml"] = df["title"].apply(parse_volume_ml)

    # 5.5 关键数值列：仅在 price > 0 且 sold 非空时纳入"销售分析"
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["sold"] = pd.to_numeric(df["sold"], errors="coerce")
    df["available"] = pd.to_numeric(df["available"], errors="coerce")

    df = df[(df["price"] > 0) & (df["price"].notna())].copy()

    # 5.6 派生指标
    df["revenue_est"] = df["price"] * df["sold"]  # 估算总成交额
    # 售罄率代理：sold / (sold + available)
    df["sell_through"] = df["sold"] / (df["sold"] + df["available"])
    # 单价 / 容量 = 每毫升单价
    df["price_per_ml"] = df["price"] / df["volume_ml"]

    # 5.7 价格分段
    df["price_band"] = pd.cut(
        df["price"],
        bins=[0, 20, 40, 60, 100, np.inf],
        labels=["≤$20", "$20-40", "$40-60", "$60-100", ">$100"],
        right=True,
    )

    # 5.8 BI 友好的补充字段
    df["is_us_seller"] = (df["country"] == "United States").astype(int)
    # 数据快照日期：取最大 lastUpdated 当作"今天"，做新近度
    snapshot = df["lastUpdated_dt"].max()
    df["recency_days"] = (snapshot - df["lastUpdated_dt"]).dt.days
    # 销量梯队：用 90/70/40/0 分位数划分
    sold_clean = df["sold"].dropna()
    if len(sold_clean) > 0:
        q90, q70, q40 = sold_clean.quantile([0.9, 0.7, 0.4]).values
        df["sales_tier"] = pd.cut(
            df["sold"],
            bins=[-np.inf, q40, q70, q90, np.inf],
            labels=["Tail", "Mid", "Strong", "Hero"],
        )
    else:
        df["sales_tier"] = np.nan

    report = CleanReport(
        name=gender,
        raw_rows=raw_rows,
        rows_after_clean=len(df),
        **missing_report,
    )
    return df.reset_index(drop=True), report


def _attach_brand_tier(df: pd.DataFrame) -> pd.DataFrame:
    """根据品牌均价的分位数把品牌划成 4 个定位（Budget / Mass / Premium / Luxury）。

    用品牌均价（而非中位数）能更准确反映品牌的"心理价位锚"。
    样本量 < 5 的品牌归到 Unknown，避免极端值噪声。
    """
    brand_avg = (
        df.groupby("brand_clean")
        .agg(brand_avg_price=("price", "mean"), brand_listings=("price", "size"))
        .reset_index()
    )
    # 仅对样本量 >= 5 的品牌打 tier，其余打 "Unknown"
    enough = brand_avg["brand_listings"] >= 5
    qs = brand_avg.loc[enough, "brand_avg_price"].quantile([0.25, 0.5, 0.75]).values
    bins = [-np.inf, qs[0], qs[1], qs[2], np.inf]
    labels = ["Budget", "Mass", "Premium", "Luxury"]
    tier = pd.cut(brand_avg["brand_avg_price"], bins=bins, labels=labels).astype(str)
    tier = tier.mask(~enough, "Unknown")
    tier = tier.mask(brand_avg["brand_clean"] == "Unbranded", "Unbranded")
    brand_avg["brand_tier"] = tier
    return df.merge(brand_avg, on="brand_clean", how="left")


def load_clean_data(
    men_path: Path = MEN_CSV, women_path: Path = WOMEN_CSV
) -> tuple[pd.DataFrame, list[CleanReport]]:
    """加载并清洗两份数据，返回合并 DataFrame 与清洗报告。

    Returns
    -------
    df : pd.DataFrame
        合并后的分析层数据，含 ``gender`` 列区分男女款。
    reports : list[CleanReport]
        每份数据的清洗摘要。
    """
    men, men_rep = _load_one(men_path, gender="Men")
    women, women_rep = _load_one(women_path, gender="Women")
    df = pd.concat([men, women], ignore_index=True)
    df = _attach_brand_tier(df)
    # 调整列顺序，让"原始字段 → 清洗字段 → 派生字段"分组清晰
    return df, [men_rep, women_rep]


# ---------------------------------------------------------------------------
# 6. BI 友好的一表流导出
# ---------------------------------------------------------------------------
# 给 BI 工具（Power BI / Tableau / Quick BI）友好的列名：英文 + snake_case，
# 保留中文摘要列方便国内 BI 团队直接看。
_BI_COLUMNS_RENAME = {
    "lastUpdated_dt": "last_updated_at",
    "priceWithCurrency": "price_with_currency",
    "availableText": "available_text",
    "itemLocation": "item_location",
}


def export_bi_table(df: pd.DataFrame, out_path: Path) -> Path:
    """导出 BI / Dashboard 友好的合并清洗总表。

    特点
    ----
    - **一行一商品**：男女合并后仍保留 ``gender`` 列做切片维度
    - **列名 snake_case** + 重要派生指标全部齐备
    - **UTF-8-SIG**：Excel / Power BI 默认编码兼容
    - 同时导出 Parquet（如有 pyarrow），保证列类型不丢失
    """
    keep_cols = [
        # 原始字段
        "gender", "brand", "title", "type",
        "price", "priceWithCurrency", "available", "availableText",
        "sold", "lastUpdated", "itemLocation",
        # 清洗 / 派生字段
        "brand_clean", "type_clean",
        "lastUpdated_dt", "country", "region",
        "volume_ml", "revenue_est", "sell_through", "price_per_ml",
        "price_band", "is_us_seller", "recency_days", "sales_tier",
        "brand_avg_price", "brand_listings", "brand_tier",
    ]
    out_df = df[keep_cols].rename(columns=_BI_COLUMNS_RENAME).copy()
    # 把 categorical 还原为字符串，BI 工具更友好
    for col in out_df.select_dtypes(include=["category"]).columns:
        out_df[col] = out_df[col].astype(str)
    # 时间列保留 ISO 字符串
    if "last_updated_at" in out_df.columns:
        out_df["last_updated_at"] = out_df["last_updated_at"].dt.strftime("%Y-%m-%d %H:%M:%S")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    # 尝试 Parquet（更适合大 BI 引擎）
    try:
        parquet_path = out_path.with_suffix(".parquet")
        # parquet 不接受 stringified datetime，要重新转回
        out_df_pq = out_df.copy()
        if "last_updated_at" in out_df_pq.columns:
            out_df_pq["last_updated_at"] = pd.to_datetime(
                out_df_pq["last_updated_at"], errors="coerce"
            )
        out_df_pq.to_parquet(parquet_path, index=False)
    except Exception:  # pyarrow 未安装时静默跳过
        pass
    return out_path


__all__ = [
    "load_clean_data",
    "export_bi_table",
    "normalize_type",
    "parse_location",
    "parse_volume_ml",
    "CleanReport",
    "PROJECT_ROOT",
    "DATA_DIR",
]
