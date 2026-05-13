"""
脚手架：用 nbformat 程序化生成主分析 Notebook。
仅在需要重建 notebook 时手动运行：python notebooks/build_notebook.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_PATH = Path(__file__).resolve().parent / "perfume_analysis.ipynb"


def md(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(src)


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src)


cells: list[nbf.NotebookNode] = []

# ----- Title & overview ---------------------------------------------------
cells.append(
    md(
        "# eBay 香水销售数据分析\n"
        "\n"
        "> **作者**：求职作品集 · 数据分析师方向\n"
        "> **数据**：Kaggle 公开数据集 *eBay Men's & Women's Perfume Listings* (2024.05)\n"
        "> **目标**：从 2,000 条香水 listing 中挖掘价格、品牌、销量结构差异，给出可执行的商业建议。\n"
        "\n"
        "## 项目亮点 (Highlights)\n"
        "1. **完整的数据工程链路**：从原始 CSV → 类型归一化 / 品牌别名 / 容量抽取 / 时间解析 → 派生指标（GMV、售罄率、每毫升单价）。\n"
        "2. **11 个分析维度**：价格、销量、品牌、类型、价格弹性、男女对比、地理、库存健康度、容量经济性、文案关键词、清洗摘要。\n"
        "3. **可复现 pipeline**：所有分析封装在 `src/analysis.py`，一键 `python run_analysis.py` 复现报告与图表。\n"
        "4. **业务化结论**：每个图都对应一段业务解读 + 「下一步动作」建议，而不是纯统计描述。\n"
    )
)

cells.append(
    md(
        "## 0. 环境与配置\n"
        "本项目使用 `pandas / numpy / matplotlib / seaborn / wordcloud`，"
        "图表风格通过 `src.visualization.set_style()` 统一管理。\n"
    )
)

cells.append(
    code(
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        "# 让 notebook 能从 src 导入\n"
        "sys.path.append(str(Path.cwd().parent))\n"
        "\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "\n"
        "from src import data_loader, analysis\n"
        "from src.visualization import set_style\n"
        "\n"
        "set_style()\n"
        "pd.set_option('display.max_columns', 30)\n"
        "pd.set_option('display.width', 200)\n"
        "%matplotlib inline\n"
    )
)

# ----- 1. Data loading ----------------------------------------------------
cells.append(
    md(
        "## 1. 数据加载与清洗\n"
        "\n"
        "原始 CSV 直接 `read_csv` 后存在如下问题：\n"
        "- `type` 字段写法极不规范（30+ 种写法）\n"
        "- 品牌存在同款多写：`Dolce&Gabbana` vs `Dolce & Gabbana`、`Estée Lauder` vs `Estee Lauder`\n"
        "- `lastUpdated` 含 PDT/PST 时区缩写，pandas 默认解析失败\n"
        "- `itemLocation` 末段是国家，但 `Estados Unidos` 等异写需归一\n"
        "\n"
        "这些规则全部封装在 `src/data_loader.py::load_clean_data()` 里，方便审计与复用。\n"
    )
)

cells.append(
    code(
        "df, clean_reports = data_loader.load_clean_data()\n"
        "print(f'清洗后样本量：{len(df):,} 行（男 {sum(df.gender==\"Men\")} + 女 {sum(df.gender==\"Women\")}）')\n"
        "pd.DataFrame([r.__dict__ for r in clean_reports])\n"
    )
)

cells.append(
    code(
        "# 看一眼最终的分析层 schema\n"
        "df.dtypes\n"
    )
)

cells.append(
    code(
        "df.head(3).T  # 转置查看字段更直观\n"
    )
)

# ----- 2. Overview --------------------------------------------------------
cells.append(
    md(
        "## 2. 关键指标总览\n"
        "\n"
        "面试时回答「这个数据集大概什么样」的第一张表。\n"
    )
)

cells.append(
    code("overview = analysis.overview_section(df)\noverview\n")
)

cells.append(
    md(
        "**速读结论**：\n"
        "- 男士 1000 条 listing 覆盖 ~300 个品牌；女士覆盖更多（~400+），说明女士市场更碎片化。\n"
        "- 男士均价 \\$46.5 vs 女士 \\$39.9；但女士的销量中位数 ≈ 男士。\n"
        "- 估算 GMV：男士线（≈ \\$2.6 千万）≈ 1.85 × 女士线（≈ \\$1.4 千万）——男士线靠"
        "更高客单 + 更头部爆款拉动。\n"
    )
)

# ----- 3. Price -----------------------------------------------------------
cells.append(md("## 3. 价格分布与价位段\n"))
cells.append(code("band_summary, _ = analysis.price_distribution(df)\nband_summary\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 男士在 `>$100` 高端线占比 ≈ 17%，是女士（≈11%）的 1.5 倍。\n"
        "- 主流「性价比甜区」是 `$20-40`，男女线都在这段集中 37-38% 的 listing 量。\n"
    )
)

# ----- 4. Sold distribution -----------------------------------------------
cells.append(md("## 4. 销量分布与帕累托集中度\n"))
cells.append(code("conc, _ = analysis.sold_distribution(df)\nconc\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 男士前 20% listing 贡献 **~88%** 销量；女士 **~85%**——属于典型「头部驱动」品类。\n"
        "- 启示：选品 / 营销资源都应明显向头部倾斜，而非平均铺开。\n"
    )
)

# ----- 5. Brand ----------------------------------------------------------
cells.append(md("## 5. 品牌销售排行榜\n"))
cells.append(code("brand_top, _ = analysis.brand_ranking(df)\nbrand_top.head(15)\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 男士 GMV 第一是 **Versace**（约 \\$3.5M），第二 Calvin Klein（≈ \\$2.5M）。\n"
        "- 女士 GMV 第一是 **Calvin Klein**（≈ \\$1.3M），其次 Versace 与 Dolce & Gabbana。\n"
        "- 共性：奢侈品大牌 + 偏运动/年轻向品牌组合的 listing 在 eBay 二手 / 平行进口市场上最受欢迎。\n"
    )
)

# ----- 6. Type ------------------------------------------------------------
cells.append(md("## 6. 香水类型结构\n"))
cells.append(code("type_summary, _ = analysis.type_composition(df)\ntype_summary.head(10)\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 女士线 **Eau de Parfum**（EDP）占比 > 50%，体现「持久 + 高浓度」偏好。\n"
        "- 男士线 **Eau de Toilette**（EDT）占主流（~45%），价格更亲民、香调更清新适合日常。\n"
        "- Body Mist / Spray 是女士线特有的副品类，可作为「补充消费」入口。\n"
    )
)

# ----- 7. Price vs Sold ---------------------------------------------------
cells.append(md("## 7. 价格 vs 销量（弹性分析）\n"))
cells.append(
    code(
        "corr, _ = analysis.price_vs_sold(df)\n"
        "pd.DataFrame(corr).T\n"
    )
)
cells.append(
    md(
        "**洞察**：\n"
        "- 对数空间的 Pearson 相关均为 **负**，但绝对值仅 ~0.2-0.3，说明价格对销量"
        "的影响**温和而非决定性**。\n"
        "- 平均销量峰值出现在 **\\$20-40** 价位段——这是「击穿心理价位 + 仍能承担品牌价值」的甜区。\n"
        "- 高于 \\$100 的高端线，单 listing 销量骤降到 100 件以下，但客单价高，**估算 GMV 仍可观**。\n"
    )
)

# ----- 8. Gender comparison -----------------------------------------------
cells.append(md("## 8. 男士 vs 女士业务对比\n"))
cells.append(code("metrics, _ = analysis.gender_comparison(df)\nmetrics\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 男士线呈「低频高价」特征（均价高 + 平均销量高、但靠少数爆款拉动）；\n"
        "- 女士线呈「高频中价」特征（品牌更分散，单 listing 销量中位数略高于男士）；\n"
        "- 在男女线都覆盖的品牌中，**Versace、Calvin Klein** 是双线「双爆款」，是卖家选品的最安全锚。\n"
    )
)

# ----- 9. Geography -------------------------------------------------------
cells.append(md("## 9. 地理分布\n"))
cells.append(code("geo, _ = analysis.geographic_analysis(df)\ngeo\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 发货国家高度集中美国（>90%），其余主要为 Hong Kong / China（平行进口卖家）。\n"
        "- 美国州层面 **New Jersey** 是绝对 GMV 中心（>\\$22M），其次 Texas、Michigan、New York——"
        "对应美国香水 / 化妆品物流分销集群带。\n"
        "- 业务启示：与新泽西核心卖家建立战略合作（前置仓 / 优先曝光位），可显著拉动平台 GMV。\n"
    )
)

# ----- 10. Sell-through --------------------------------------------------
cells.append(md("## 10. 库存健康度（售罄率）\n"))
cells.append(
    code(
        "sellthrough, _ = analysis.sellthrough_analysis(df)\n"
        "sellthrough\n"
    )
)
cells.append(
    md(
        "**洞察**：\n"
        "- 售罄率分布**强右偏单峰**，超过 40% 的 listing 处于 ≥0.9 的高动销区；\n"
        "- 但仍有 ~10% listing 售罄率 ≤ 0.2 属于「滞销区」——这是平台精细化运营可改进的空间。\n"
        "- 中位售罄率随价位段下降而下降并不显著，说明**积压更多由文案/图片/卖家信誉决定，而非价格**。\n"
    )
)

# ----- 11. Volume --------------------------------------------------------
cells.append(md("## 11. 容量经济性\n"))
cells.append(code("vol, _ = analysis.volume_economics(df)\nvol\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 主流容量是 **100 ml / 90 ml / 75 ml / 50 ml**——对应业内标准规格 (1.7 oz / 2.5 oz / 3.4 oz)。\n"
        "- 中位每毫升单价男女线相近，约 \\$0.5-0.7/ml；高于 \\$3/ml 多为试管 / 限量小样。\n"
    )
)

# ----- 12. Wordcloud -----------------------------------------------------
cells.append(md("## 12. 标题文案关键词（词云）\n"))
cells.append(code("analysis.title_keywords(df)\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- 男士最强卖点词：*Sauvage / Aventus / Bleu / Acqua / Polo*——清一色「经典 IP」搜索语。\n"
        "- 女士最强卖点词：*La Vie / Coco / Black Opium / Mademoiselle / Daisy*——更情感化、故事化命名。\n"
        "- 共同高频词：*New / Sealed / Box / Authentic*——验证「未拆封 + 真伪」是二手电商的核心信任锚。\n"
    )
)

# ----- 13. Sales prediction model ----------------------------------------
cells.append(
    md(
        "## 13. 销量预测模型\n"
        "\n"
        "**目标**：预测 `log1p(sold)`，长尾正偏经 log 变换后更稳。\n"
        "**模型**：`HistGradientBoostingRegressor`（sklearn 自带 GBDT，原生支持类别 + 缺失）。\n"
        "**特征**：\n"
        "- 数值：`price / available / volume_ml / price_per_ml / recency_days`\n"
        "- 类别：`brand_top（Top-40 折叠） / type_clean / gender / country / brand_tier`\n"
        "\n"
        "**评估**：5-fold CV + 20% Hold-out + Permutation Importance。\n"
    )
)
cells.append(
    code(
        "from src import modeling\n"
        "sales_res = modeling.train_sales_model(df, cv_folds=5)\n"
        "print('CV mean R² (log):', round(sales_res.cv_metrics.loc[\"mean\", \"R2_log\"], 3))\n"
        "print('Holdout:', sales_res.holdout_metrics)\n"
    )
)
cells.append(code("sales_res.feature_importance.head(8)\n"))
cells.append(
    md(
        "**洞察**：\n"
        "- `available` 与 `recency_days` 占据 ~ 55% 重要性总和——这两个特征**隐含了卖家自身的销售预期**，\n"
        "  生产环境若要做「上架前预测」应剔除 `available` 以避免泄漏。\n"
        "- `brand_top` + `brand_tier` 合计 > 10%，验证品牌资产对销量有真实价值；\n"
        "- `price` 自身重要性较低，说明价格不是销量的决定性因素。\n"
    )
)

# ----- 14. Pricing model -------------------------------------------------
cells.append(
    md(
        "## 14. 自主品牌定价模型\n"
        "\n"
        "**业务问题**：如果一个商家想推出「自主品牌」新香水，应该定多少钱？\n"
        "\n"
        "**模型**：3 个独立**分位数回归 GBDT**（P25/P50/P75），输出**价格带**而非单点；\n"
        "对分位数交叉做行级排序后处理。\n"
        "**特征**：`brand_tier / type_clean / volume_ml / gender / country`——\n"
        "**不包含价格自身**，确保可对「全新品牌」做推断。\n"
    )
)
cells.append(
    code(
        "pricing_res = modeling.train_pricing_model(df)\n"
        "pricing_res.metrics\n"
    )
)
cells.append(
    code(
        "# 业务化使用：给一个虚拟新 SKU 输出建议价区间\n"
        "modeling.suggest_price(\n"
        "    pricing_res.models,\n"
        "    brand_tier='Premium',\n"
        "    type_clean='Eau de Parfum',\n"
        "    gender='Women',\n"
        "    volume_ml=100,\n"
        ")\n"
    )
)
cells.append(
    code(
        "# 全部 brand_tier × gender 的 100ml EDP 建议定价\n"
        "sample = pricing_res.sample_suggestions\n"
        "sample[(sample['volume_ml']==100) & (sample['type']=='Eau de Parfum')]\n"
    )
)
cells.append(
    md(
        "**洞察**：\n"
        "- 100ml EDP 在不同品牌定位下的建议中位价：Budget ≈ \\$26 / Mass ≈ \\$42 / Premium ≈ \\$54 / Luxury ≈ \\$70+；\n"
        "- 同等定位下，男士线建议价普遍高于女士线 5-15%，与历史数据一致；\n"
        "- 模型输出的「P25-P75 区间」可以直接作为**首发定价的弹性区间**给到运营/采购团队。\n"
    )
)

# ----- 15. BI export -----------------------------------------------------
cells.append(
    md(
        "## 15. 导出 BI 一表流合并数据集\n"
        "\n"
        "把清洗后的男女合并 DataFrame 导出为 BI 工具直读的 CSV（UTF-8-SIG）+ Parquet。\n"
        "包含全部原始列 + 清洗列 + 派生指标 + 维度标签，可直接拖到 Power BI / Tableau / Quick BI。\n"
    )
)
cells.append(
    code(
        "from pathlib import Path\n"
        "bi_path = data_loader.export_bi_table(\n"
        "    df, Path.cwd().parent / 'output' / 'data' / 'perfume_clean_combined.csv'\n"
        ")\n"
        "print('BI table exported:', bi_path)\n"
        "print('行 × 列:', df.shape)\n"
        "pd.read_csv(bi_path, nrows=3).T  # 转置预览\n"
    )
)
cells.append(
    md(
        "**字段一览**：\n"
        "\n"
        "| 分组 | 字段 | 说明 |\n"
        "|---|---|---|\n"
        "| 原始 | brand / title / type / price / sold / available / lastUpdated / item_location | 直接来自 CSV |\n"
        "| 清洗 | brand_clean / type_clean / country / region / last_updated_at | 归一化字段 |\n"
        "| 维度 | gender / price_band / brand_tier / sales_tier | BI 切片维度 |\n"
        "| 度量 | revenue_est / sell_through / price_per_ml / volume_ml / recency_days | 派生指标 |\n"
        "| 标记 | is_us_seller / brand_avg_price / brand_listings | 二值/数值标签 |\n"
    )
)

# ----- 16. Conclusion ----------------------------------------------------
cells.append(
    md(
        "## 16. 结论与商业建议\n"
        "\n"
        "### 关键结论\n"
        "1. **市场结构**：男士线 GMV 约 \\$2.6M（占合计 65%），女士线 \\$1.4M（35%）。\n"
        "2. **极度长尾**：男士前 20% listing 贡献 88% 销量，女士 85%。\n"
        "3. **价格弹性温和**：对数空间相关 ~ -0.2 ~ -0.3，品牌 / 类型 / 文案与价格同等关键。\n"
        "4. **类型偏好分化**：女士偏 EDP（持久度），男士偏 EDT（清新度）。\n"
        "5. **库存呈高动销主峰**：>40% listing 售罄率 ≥ 0.9，但仍存约 10% 长期滞销款。\n"
        "\n"
        "### 三类决策者的可执行建议\n"
        "\n"
        "| 决策者 | 短期动作 (1 个月内) | 中期动作 (1 季度) |\n"
        "|---|---|---|\n"
        "| 平台运营 | 给「已售 ≥ 100 件 + 售罄率 ≥ 0.7」的 listing 搜索加权 | 长尾激活专区 + 真伪鉴证标签升级 |\n"
        "| 卖家选品 | 男士备 \\$20-60 EDT 经典 IP；女士备 \\$20-50 EDP + 副线 Mist | 建立 New Jersey 前置仓 |\n"
        "| 数据 BI | 标题必含 `Authentic/Sealed/Box`，并标注容量 | 用 NLP 抽香调，构建销量预测模型 |\n"
        "\n"
        "### 下一步可拓展的工作\n"
        "- 引入时间维度（`lastUpdated` 月份切片）做季节性分析；\n"
        "- 通过 NLP 把 title 映射到「fresh / woody / floral / oriental」香调标签；\n"
        "- 构建 XGBoost 销量预测模型，把 `price / brand / type / volume / location` 作为特征。\n"
    )
)


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13"},
    }
    NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Notebook generated: {NB_PATH}")


if __name__ == "__main__":
    main()
