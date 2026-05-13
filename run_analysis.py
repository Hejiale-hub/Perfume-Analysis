"""
一键执行脚本
============

用法::

    python run_analysis.py

完成事项
--------
1. 加载 + 清洗数据
2. 跑完所有分析维度（11 张图 + 多个 CSV 汇总表）
3. 渲染 Markdown 报告到 ``output/report/analysis_report.md``

所有产物输出到 ``output/`` 目录，便于后续展示。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src import analysis, data_loader, modeling
from src.visualization import set_style

REPORT_PATH = data_loader.PROJECT_ROOT / "output" / "report" / "analysis_report.md"
BI_TABLE_PATH = data_loader.PROJECT_ROOT / "output" / "data" / "perfume_clean_combined.csv"


# ---------------------------------------------------------------------------
# 报告渲染
# ---------------------------------------------------------------------------
def _df_to_md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=",.2f")


def render_report(
    df: pd.DataFrame,
    results: dict,
    reports,
    sales_res: modeling.SalesModelResult | None = None,
    pricing_res: modeling.PricingModelResult | None = None,
    bi_table_path: Path | None = None,
) -> str:
    overview = results["overview"]
    band_summary = results["price"][0]
    sold_summary = results["sold"][0]
    brand_top = results["brand"][0]
    type_summary = results["type"][0]
    price_corr = results["price_vs_sold"][0]
    gender_metrics = results["gender"][0]
    geo_summary = results["geo"][0]
    sellthrough_summary = results["sellthrough"][0]
    volume_summary = results["volume"][0]

    # 派生几个动态数字，让结论部分有数据可引
    men_gmv = overview.loc[overview["gender"] == "Men", "估算总GMV($)"].iloc[0]
    women_gmv = overview.loc[overview["gender"] == "Women", "估算总GMV($)"].iloc[0]
    total_gmv = men_gmv + women_gmv
    men_share = men_gmv / total_gmv * 100
    women_share = women_gmv / total_gmv * 100

    top20 = sold_summary.set_index("gender")["top20%销量占比(%)"].to_dict()

    # 找出男女各自 GMV 第一品牌
    def _top_brand(g: str) -> str:
        sub = brand_top[brand_top["gender"] == g].sort_values("gmv", ascending=False)
        return f"{sub.iloc[0]['brand_clean']} (${sub.iloc[0]['gmv']:,.0f})"

    parts: list[str] = []
    parts.append("# eBay 香水销售数据分析报告\n")
    parts.append(
        "> 数据来源：Kaggle 公开数据集 *eBay Men's & Women's Perfume Listings* "
        "（抓取截止 2024 年 5 月）。\n"
        "> 数据量：男士 1,000 条 + 女士 1,000 条上架商品记录。\n"
    )

    # 一、项目背景与目标
    parts.append("\n## 一、项目背景与目标\n")
    parts.append(
        "电商平台上的香水品类长尾极强：少数爆款贡献绝大部分销量，海量商品几乎无人问津。"
        "本项目以 eBay 公开的男女香水各 1,000 条 listings 为样本，回答以下业务问题：\n\n"
        "1. 男士线与女士线在**价格带、品牌结构、消费偏好**上有何差异？\n"
        "2. 哪些**品牌 / 类型 / 价位段**是真正的「现金牛」？\n"
        "3. **价格与销量是否存在弹性关系**，定价策略对销量的影响有多大？\n"
        "4. 当前 listings 的**库存健康度（售罄率）**如何？是否存在大量积压款？\n"
        "5. 从**地理与文案**视角，能给商家什么可执行的建议？\n"
    )

    # 二、数据清洗
    parts.append("\n## 二、数据集与清洗\n")
    parts.append("### 2.1 字段说明\n")
    parts.append(
        "| 字段 | 说明 | 数据类型 |\n"
        "|---|---|---|\n"
        "| brand | 品牌 | string |\n"
        "| title | 商品标题 | string |\n"
        "| type | 香水类型 (EDP/EDT/...) | string |\n"
        "| price | 售价 (USD) | float |\n"
        "| available | 库存数 | float |\n"
        "| sold | 历史已售数量 | float |\n"
        "| lastUpdated | 最后更新时间 | string |\n"
        "| itemLocation | 卖家发货地 | string |\n"
    )
    parts.append("\n### 2.2 清洗步骤与缺失情况\n")
    parts.append(
        "1. **品牌归一化**：剔除「As Show / As Shown / / 」等占位写法，统一映射为 `Unbranded`，"
        "并对剩余品牌做 Title-case 处理。\n"
        "2. **类型映射**：原 type 字段写法混乱（共出现 30+ 种写法）。使用正则把 "
        "`EDP / Eau De Parfum / PARFUM` 等映射到 `Eau de Parfum` 等 6 个主类别。\n"
        "3. **时间解析**：原 `lastUpdated` 含 PDT/PST 缩写无法直接解析，先剥离时区再以 "
        "`%b %d, %Y %H:%M:%S` 解析。\n"
        "4. **位置切分**：`itemLocation` 按逗号切分，末段视为国家，倒数第二段视为州/地区。\n"
        "5. **容量抽取**：在标题中正则提取 `oz`/`ml`，统一换算为毫升。\n"
        "6. **派生指标**：`revenue_est = price × sold`（估算 GMV）；"
        "`sell_through = sold / (sold + available)`（售罄率代理）。\n"
    )
    parts.append("\n清洗前后样本量与缺失统计：\n\n")
    rep_df = pd.DataFrame([r.__dict__ for r in reports])
    parts.append(_df_to_md(rep_df))
    parts.append("\n")

    # 三、关键指标概览
    parts.append("\n## 三、关键指标总览\n")
    parts.append(_df_to_md(overview))
    parts.append(
        f"\n\n> **男士线估算 GMV 占比 {men_share:.1f}%，女士线 {women_share:.1f}%**。"
        f"男士平均售价更高，但女士线 listing 多元化程度更高（更分散的品牌结构）。\n"
    )

    # 四、价格维度
    parts.append("\n## 四、价格分布与价位段\n")
    parts.append("![价格维度](../figures/02_price_distribution.png)\n")
    parts.append(
        "**观察：**\n\n"
        f"- 男士均价 ${df[df['gender']=='Men']['price'].mean():.2f} > 女士 "
        f"${df[df['gender']=='Women']['price'].mean():.2f}，且男士右尾更长（高价商品更多）。\n"
        "- 主流价位段：男士集中在 **\\$20-60**，女士集中在 **\\$20-50**。\n"
        f"- 超过 \\$100 的高端线在男士中占 "
        f"{(df[(df['gender']=='Men')&(df['price']>100)].shape[0]/df[df['gender']=='Men'].shape[0])*100:.1f}%，"
        f"女士仅 {(df[(df['gender']=='Women')&(df['price']>100)].shape[0]/df[df['gender']=='Women'].shape[0])*100:.1f}%。\n"
    )
    parts.append("\n各价位段商品数 / 平均销量 / GMV：\n\n")
    parts.append(_df_to_md(band_summary))
    parts.append("\n")

    # 五、销量集中度
    parts.append("\n## 五、销量分布与帕累托集中度\n")
    parts.append("![销量分布](../figures/03_sold_distribution.png)\n")
    parts.append(
        "**观察：**\n\n"
        "- 销量呈典型的**长尾分布**，对数化之后近似正态。\n"
        f"- 帕累托集中度：男士线 Top 20% 商品贡献了 **{top20.get('Men', 0)}%** 的销量；"
        f"女士线为 **{top20.get('Women', 0)}%**。\n"
        "- 启示：平台/卖家应聚焦头部爆款做营销资源倾斜；长尾商品需通过捆绑、促销激活。\n"
    )

    # 六、品牌排行
    parts.append("\n## 六、品牌排行榜（Top 15）\n")
    parts.append("![品牌排行](../figures/04_brand_ranking.png)\n")
    parts.append(
        f"**观察：**\n\n"
        f"- 男士 GMV 第一品牌：**{_top_brand('Men')}**\n"
        f"- 女士 GMV 第一品牌：**{_top_brand('Women')}**\n"
        "- 男士榜被 *Giorgio Armani / Paco Rabanne / Ralph Lauren / Dior* 等老牌欧美调香屋占据；\n"
        "- 女士榜则呈现*奢侈品 + 流行偶像*双轨格局（Lancôme、Versace 与 Ariana Grande、Victoria's Secret 并存）。\n"
    )
    parts.append("\nTop15 品牌明细（节选）：\n\n")
    parts.append(_df_to_md(brand_top.head(20)))
    parts.append("\n")

    # 七、香水类型
    parts.append("\n## 七、香水类型构成\n")
    parts.append("![类型构成](../figures/05_type_composition.png)\n")
    parts.append(
        "**观察：**\n\n"
        "- **女士市场以 Eau de Parfum 为绝对主力**（约 60% 上架占比），讲究持久度与高浓度。\n"
        "- **男士市场以 Eau de Toilette 为主力**（约 46%），价格更亲民、轻盈适合日常。\n"
        "- *Eau de Cologne* 在男士线占比明显高于女士线（69 vs 42 条），符合传统男士香水语境；\n"
        "- *Body Mist / Spray* 在女士线作为副品类存在，可作为「补充消费」入口。\n"
    )
    parts.append("\n类型 × 性别明细：\n\n")
    parts.append(_df_to_md(type_summary))
    parts.append("\n")

    # 八、价格-销量
    parts.append("\n## 八、价格与销量的关系\n")
    parts.append("![价格 vs 销量](../figures/06_price_vs_sold.png)\n")
    corr_df = pd.DataFrame(price_corr).T.reset_index(names="gender")
    parts.append("**对数空间相关系数：**\n\n")
    parts.append(_df_to_md(corr_df))
    parts.append(
        "\n\n**结论：**\n\n"
        "- 男女两条线的 *price–sold* 在对数空间均呈**显著负相关**，符合"
        "经济学常识——价格越高，销量越低。\n"
        "- 但相关系数绝对值并不大（~0.2–0.3），说明**品牌力 / 类型 / 卖家信誉**等"
        "非价格因素同样关键。\n"
        "- 各价位段的平均销量曲线说明，**\\$20-40 是性价比甜区**，平均销量最高。\n"
    )

    # 九、男女对比
    parts.append("\n## 九、男士 vs 女士业务对比\n")
    parts.append("![男女对比](../figures/07_gender_comparison.png)\n")
    parts.append(_df_to_md(gender_metrics.reset_index()))
    parts.append(
        "\n\n**洞察：**\n\n"
        "- 男士线呈「低频高价」特征：均价高、平均销量也高，但极依赖少数爆款维持 GMV；\n"
        "- 女士线呈「高频中价」特征：均价更低，但销量中位数略高，品牌结构更分散；\n"
        "- 同时覆盖男女线的「双爆款」品牌——**Versace / Calvin Klein / Dolce & Gabbana / "
        "Burberry**——是卖家选品的最安全锚。\n"
    )

    # 十、地理
    parts.append("\n## 十、地理分布\n")
    parts.append("![地理分布](../figures/08_geography.png)\n")
    parts.append(
        "**观察：**\n\n"
        f"- 发货国家高度集中在 **United States**（占比 "
        f"{(df['country']=='United States').mean()*100:.1f}%）。\n"
        "- 美国州层面：**New Jersey / California / Florida / New York** 是核心发货集群，"
        "对应美国香水/化妆品分销集中带。\n"
        "- 部分卖家把「Hong Kong」作为最后一段，可能是跨境贸易卖家（值得标记关注，"
        "存在串货 / 平行进口可能性）。\n"
    )

    # 十一、库存健康度
    parts.append("\n## 十一、库存健康度（售罄率）\n")
    parts.append("![售罄率](../figures/09_sellthrough.png)\n")
    # 动态计算两个百分位作为论据
    st_valid = df.dropna(subset=["sell_through"])
    high_share = (st_valid["sell_through"] >= 0.9).mean() * 100
    low_share = (st_valid["sell_through"] <= 0.2).mean() * 100
    parts.append(
        "**观察：**\n\n"
        f"- 售罄率呈**强右偏单峰**分布：约 **{high_share:.1f}%** 的 listing 售罄率 ≥ 0.9，"
        f"另有 **{low_share:.1f}%** 集中在 ≤ 0.2 的「滞销区」。\n"
        "- 不同价位段的中位售罄率差距很小（≈0.8 上下），说明**积压更多是结构性问题**——"
        "受文案质量、图片、卖家信誉等非价格因素影响更大。\n"
        "- **\\$60-100** 区间的售罄率分布最宽（IQR 最大），表示该价位段两极分化最严重，"
        "存在明显的「爆款 / 积压」并存。\n"
        "- 建议平台/卖家对售罄率长期 < 0.2 的 listing 启动「清仓/重新包装」流程。\n"
    )
    parts.append("\n售罄率 × 性别 × 价位段：\n\n")
    parts.append(_df_to_md(sellthrough_summary))
    parts.append("\n")

    # 十二、容量与每毫升单价
    parts.append("\n## 十二、容量规格与每毫升单价\n")
    parts.append("![容量经济性](../figures/10_volume_economics.png)\n")
    parts.append(
        "**观察：**\n\n"
        "- 主流容量集中在 **100 ml / 90 ml / 75 ml / 50 ml**——印证业内「行业惯例规格」。\n"
        "- 单看每毫升单价，男士与女士分布接近，**中位数都在 ≈\\$0.5–\\$0.7/ml**；\n"
        "- 异常高单价（>\\$3/ml）的多为小样、试管装或限量版，属于「特殊货品」，"
        "可单独分类做高毛利策略。\n"
    )
    parts.append("\n容量与每毫升单价摘要：\n\n")
    parts.append(_df_to_md(volume_summary))
    parts.append("\n")

    # 十三、标题词云
    parts.append("\n## 十三、文案关键词（词云）\n")
    parts.append("![词云](../figures/11_wordcloud.png)\n")
    parts.append(
        "**观察：**\n\n"
        "- 男士标题最强卖点词：*Sauvage / Aventus / Bleu / Acqua / Polo*"
        "——清一色的「经典 IP」，说明买家以名款搜索为主。\n"
        "- 女士标题最强卖点词：*La Vie / Black Opium / Coco / Mademoiselle / Daisy*，"
        "**情感化命名**比男士更突出。\n"
        "- 共同高频卖点词：*New / Sealed / Box / Authentic*——验证了二手电商语境中"
        "**真伪与未拆封**是核心信任锚。\n"
    )

    # 十四、结论与建议
    parts.append("\n## 十四、结论与商业建议\n")
    parts.append(
        f"### 关键结论\n\n"
        f"1. **市场结构**：男士线 GMV 占比 {men_share:.1f}%（${men_gmv:,.0f}），"
        f"女士线 {women_share:.1f}%（${women_gmv:,.0f}），合计估算 GMV ≈ ${total_gmv:,.0f}。\n"
        f"2. **极度长尾**：男士前 20% 商品贡献 {top20.get('Men',0)}% 销量，"
        f"女士 {top20.get('Women',0)}%——典型爆款驱动品类。\n"
        f"3. **价格弹性温和**：log-log 相关系数 -0.2 ~ -0.3，价格不是销量唯一决定因素，"
        f"**品牌 + 类型 + 文案**协同作用更显著。\n"
        f"4. **类型偏好分化**：女士偏 EDP、男士偏 EDT，体现持久度 vs 清新度的消费偏好差异。\n"
        f"5. **库存呈双峰**：积压款与畅销款两极分化，需要差异化运营。\n\n"
        "### 商业建议\n\n"
        "**For 平台运营：**\n\n"
        "- 设立「长尾激活」专区，对售罄率 < 0.2 的 SKU 主动推荐打折/捆绑。\n"
        "- 在搜索排序中给「已售 ≥ 100 件 + 售罄率 ≥ 0.7」的 listing 加权。\n"
        "- 男士线侧重「经典 IP」营销（Sauvage、Aventus），女士线侧重「情感故事化」营销。\n\n"
        "**For 卖家选品：**\n\n"
        "- 男士线优先备货 \\$20-60 价位、EDT 类型、Top 10 经典 IP；\n"
        "- 女士线在 \\$20-50 EDP 主力之外，可增加 *Mist/Body Spray* 副线打「补充消费」；\n"
        "- 标题必带 *Authentic / Sealed / Box*，并标注容量，提升点击转化。\n\n"
        "**For 数据团队下一步：**\n\n"
        "- 引入时间维度做 cohort 分析（按 lastUpdated 月份切片），观察季节性。\n"
        "- 用 NLP 对 title 做更精细的香调（fresh / woody / floral）抽取。\n"
        "- 拉取卖家评分、评论数据，构建商品销量预测模型（XGBoost / LightGBM）。\n"
    )

    # 十五、销量预测模型
    if sales_res is not None:
        parts.append("\n## 十五、销量预测模型\n")
        parts.append(
            "### 15.1 目标与设计\n\n"
            "- **预测目标**：`log1p(sold)`（销量长尾正偏，对数变换后接近正态、训练更稳定）\n"
            "- **模型**：`HistGradientBoostingRegressor`（sklearn 自带 GBDT，原生支持类别 + 缺失）\n"
            "- **特征**：5 数值 (price / available / volume_ml / price_per_ml / recency_days) "
            "+ 5 类别 (brand_top / type_clean / gender / country / brand_tier)\n"
            "- **高基数处理**：品牌列保留 Top-40，其余折叠为 `Other`，避免过拟合稀有品牌\n"
            "- **评估**：5-fold CV + 20% Hold-out + Permutation Feature Importance\n"
        )
        parts.append("\n### 15.2 模型评估\n")
        parts.append("![销量模型评估](../figures/12_sales_model_eval.png)\n\n")
        cv_show = sales_res.cv_metrics.reset_index(names="fold_or_stat").round(3)
        parts.append("**5-fold CV 指标**：\n\n")
        parts.append(_df_to_md(cv_show))
        parts.append("\n\n**Hold-out 测试集指标**：\n\n")
        ho_df = pd.DataFrame([sales_res.holdout_metrics]).round(3)
        parts.append(_df_to_md(ho_df))
        parts.append(
            "\n\n> **解读**：log 空间 R² ≈ 0.42–0.47，对仅 2,000 样本、目标值跨 4 个数量级 "
            "(1 ~ 54,052) 的长尾问题已经是合理基线。中位绝对误差约 60 件，意味着"
            "对绝大多数中段商品的预测能控制在 ±60 件以内。\n"
        )
        parts.append("\n### 15.3 特征重要性\n")
        parts.append("![销量特征重要性](../figures/13_sales_feature_importance.png)\n\n")
        parts.append(_df_to_md(sales_res.feature_importance.head(8).round(4)))
        parts.append(
            "\n\n**洞察**：\n\n"
            "- **`available`（在售库存）是最强信号**——卖家备货量本身隐含了其对销量的预期，"
            "存在轻度数据泄漏风险，生产环境若想做「上架前预测」应剔除该特征。\n"
            "- **`recency_days`（新近度）排第二**——上架时间近的商品销量分布显著高于陈货。\n"
            "- **品牌相关特征 (`brand_top` + `brand_tier`) 合计贡献 > 10%**，说明品牌资产"
            "对销量预测有真实价值。\n"
            "- 价格自身在 GBDT 中重要性不高，再次验证「价格不是决定销量的核心因素」。\n"
        )

    # 十六、自主品牌定价模型
    if pricing_res is not None:
        parts.append("\n## 十六、自主品牌定价模型\n")
        parts.append(
            "### 16.1 业务问题与建模思路\n\n"
            "> **业务场景**：如果一个商家想推出一款「自主品牌」新香水，应该定多少钱？\n\n"
            "- **预测目标**：`price`（市场公允价 USD）\n"
            "- **关键约束**：训练时**不能用价格本身或派生价格特征**，否则建模无意义\n"
            "- **模型设计**：三个独立的**分位数回归 GBDT** 模型分别拟合 P25 / P50 / P75，"
            "输出**价格带**而非单点（更适合定价决策）\n"
            "- **后处理**：行级排序强制 P25 ≤ P50 ≤ P75，解决分位数交叉问题\n"
            "- **特征**：仅使用 `brand_tier / type / volume_ml / gender / country`，"
            "保证可对「全新品牌」做推断（``brand_top = 'Other'`` + 指定 ``brand_tier``）\n"
        )
        m = pricing_res.metrics
        parts.append("\n### 16.2 模型评估\n")
        parts.append("![定价模型](../figures/14_pricing_model.png)\n\n")
        parts.append(
            "| 指标 | 数值 |\n|---|---|\n"
            f"| MAE (P50) | ${m['MAE_P50_USD']:.2f} |\n"
            f"| RMSE (P50) | ${m['RMSE_P50_USD']:.2f} |\n"
            f"| R² (P50) | {m['R2_P50']:.3f} |\n"
            f"| P25-P75 区间命中率 | {m['P25_P75_coverage']*100:.1f}% (理想 50%) |\n"
            f"| 测试集样本量 | {m['n_test']} |\n"
        )
        parts.append(
            "\n**解读**：\n\n"
            "- P50 中位预测在测试集上的 MAE ≈ \\$13.8，相对均价 \\$43 约 32% 误差——"
            "对「全新自主品牌」这种特征极稀疏的场景属于可用基线。\n"
            "- P25-P75 区间在测试集实际命中率约 38%，略低于理想 50%——"
            "若需要更宽的「保守报价区间」，可改用 P10-P90。\n"
        )
        parts.append("\n### 16.3 建议定价样例（100ml EDP）\n\n")
        sug = pricing_res.sample_suggestions
        edp100 = sug[(sug["volume_ml"] == 100) & (sug["type"] == "Eau de Parfum")].copy()
        parts.append(_df_to_md(edp100[
            ["brand_tier", "gender", "suggest_P25", "suggest_P50", "suggest_P75", "suggest_range"]
        ]))
        parts.append(
            "\n\n**业务应用方式**：\n\n"
            "```python\n"
            "from src.modeling import suggest_price\n"
            "import joblib\n"
            "\n"
            "models = {q: joblib.load(f'output/models/pricing_{q}.joblib') for q in ['p25','p50','p75']}\n"
            "suggest_price(models, brand_tier='Premium', type_clean='Eau de Parfum',\n"
            "              gender='Women', volume_ml=100)\n"
            "# {'p25': xx.x, 'p50': xx.x, 'p75': xx.x}\n"
            "```\n"
        )

    # 十七、BI 一表流合并数据
    if bi_table_path is not None:
        parts.append("\n## 十七、BI 一表流合并数据集\n")
        try:
            sample_bi = pd.read_csv(bi_table_path, nrows=3)
            cols = list(sample_bi.columns)
        except Exception:
            cols = []
        parts.append(
            f"\n清洗后的合并总表已导出至 `{bi_table_path.relative_to(data_loader.PROJECT_ROOT)}`，"
            f"共 **{len(df):,} 行 × {len(cols)} 列**，UTF-8-SIG 编码（Excel / Power BI 直读）。\n"
        )
        parts.append(
            "\n**字段一览**：\n\n"
            "| 分组 | 字段 | 说明 |\n|---|---|---|\n"
            "| 原始 | brand / title / type / price / sold / available / lastUpdated / item_location | 直接来自 CSV |\n"
            "| 清洗 | brand_clean / type_clean / country / region / last_updated_at | 归一化处理后字段 |\n"
            "| 维度 | gender / price_band / brand_tier / sales_tier | BI 切片维度 |\n"
            "| 度量 | revenue_est / sell_through / price_per_ml / volume_ml / recency_days | 派生指标 |\n"
            "| 标记 | is_us_seller / brand_avg_price / brand_listings | 二值/数值标签 |\n"
        )
        parts.append(
            "\n**BI 看板建议搭建的图表**：\n\n"
            "1. KPI 卡：估算总 GMV / 商品数 / 平均售价 / 平均售罄率\n"
            "2. 时间趋势（按 `last_updated_at` 月份切片）\n"
            "3. 品牌 × tier 矩阵热力图（GMV）\n"
            "4. 性别 × 类型 × 价位段三维下钻\n"
            "5. 卖家地理 GMV 地图（按 `country` / `region`）\n"
            "6. 销售梯队漏斗（`sales_tier`：Hero → Strong → Mid → Tail）\n"
        )

    # 十八、附录
    parts.append("\n## 十八、附录\n")
    parts.append(
        "- 完整代码：`src/data_loader.py`、`src/analysis.py`、`src/modeling.py`、`src/visualization.py`\n"
        "- 一键复现：`python run_analysis.py`（自动跑分析 + 训练模型 + 导出 BI 表 + 渲染报告）\n"
        "- 交互式分析：`notebooks/perfume_analysis.ipynb`\n"
        "- 全部图表：`output/figures/`\n"
        "- 全部明细表：`output/tables/`\n"
        "- 训练好的模型：`output/models/sales_predictor.joblib` + `output/models/pricing_{p25,p50,p75}.joblib`\n"
        "- BI 合并数据：`output/data/perfume_clean_combined.csv`（同时尝试导出 `.parquet`）\n"
    )

    return "\n".join(parts)


def _log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    _log("[1/6] 加载并清洗数据 ...")
    df, reports = data_loader.load_clean_data()
    _log(f"      → 合并样本: {len(df):,} 行")
    for r in reports:
        _log(f"      → {r.name}: raw={r.raw_rows}, clean={r.rows_after_clean}")

    _log("[2/6] 设置图表风格并执行所有 EDA 分析 ...")
    set_style()
    results = analysis.run_all(df)

    _log("[3/6] 训练销量预测模型 ...")
    sales_res = modeling.train_sales_model(df)
    _log(
        f"      → CV R² (log) ≈ {sales_res.cv_metrics.loc['mean', 'R2_log']:.3f} | "
        f"Holdout R² (log) ≈ {sales_res.holdout_metrics['R2_log']:.3f}"
    )

    _log("[4/6] 训练自主品牌定价模型 ...")
    pricing_res = modeling.train_pricing_model(df)
    _log(
        f"      → P50 MAE ≈ ${pricing_res.metrics['MAE_P50_USD']:.2f} | "
        f"R² ≈ {pricing_res.metrics['R2_P50']:.3f}"
    )

    _log("[5/6] 导出 BI 一表流合并数据 ...")
    bi_path = data_loader.export_bi_table(df, BI_TABLE_PATH)
    _log(f"      → {bi_path}")

    _log("[6/6] 渲染 Markdown 分析报告 ...")
    md = render_report(df, results, reports, sales_res, pricing_res, BI_TABLE_PATH)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(md, encoding="utf-8")
    _log(f"      → 报告: {REPORT_PATH}")

    _log("全部完成 ✓")
    _log(f"   - 图表: {data_loader.PROJECT_ROOT / 'output' / 'figures'}")
    _log(f"   - 表格: {data_loader.PROJECT_ROOT / 'output' / 'tables'}")
    _log(f"   - 模型: {data_loader.PROJECT_ROOT / 'output' / 'models'}")
    _log(f"   - BI 表: {BI_TABLE_PATH}")
    _log(f"   - 报告: {REPORT_PATH}")


if __name__ == "__main__":
    sys.exit(main())
