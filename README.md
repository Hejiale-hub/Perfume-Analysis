# eBay 香水销售数据分析

> **求职作品集** · 数据分析 / 商业分析 / 数据建模方向
>
> 从 **2,000 条 eBay 男女香水 listings** 出发，完成「数据清洗 → 业务 EDA → 销量预测建模 → 自主品牌定价建模 → BI 看板输出」全链路。

---

## 一、项目亮点

| 维度 | 体现 |
|---|---|
| **完整数据工程** | 类型归一化、品牌别名合并、容量正则抽取、时区清洗、地理别名映射 |
| **11 个 EDA 维度** | 价格 / 销量 / 品牌 / 类型 / 价格弹性 / 男女对比 / 地理 / 售罄率 / 容量 / 标题词云 / 清洗摘要 |
| **2 个机器学习模型** | ① 销量预测（HistGBM + log 变换 + 5-fold CV + Permutation Importance）<br>② 自主品牌定价（3 个分位数 GBDT + 分位数交叉后处理 → 输出价格带） |
| **BI 一表流** | 男女合并清洗后的标准化总表，UTF-8-SIG CSV + Parquet 双格式，Power BI / Tableau / Quick BI 直读 |
| **可复现 pipeline** | `python run_analysis.py` 一键完成上述全部 6 步 |
| **业务化结论** | 每个图都对应"业务洞察 + 下一步动作"建议，不止于统计描述 |
| **专业可视化** | 14 张高分辨率图，统一风格、中文字体配置、男女配色一致 |

---

## 二、目录结构

```
perfume/
├── data/                              # 原始数据
│   ├── ebay_mens_perfume.csv          #   男士 1,000 条
│   └── ebay_womens_perfume.csv        #   女士 1,000 条
├── src/                               # 源代码模块
│   ├── data_loader.py                 #   加载 + 清洗 + 特征工程 + BI 导出
│   ├── analysis.py                    #   11 个分析维度函数
│   ├── modeling.py                    #   销量预测 + 自主品牌定价模型
│   └── visualization.py               #   图表风格统一管理
├── notebooks/
│   ├── perfume_analysis.ipynb         # 主分析 Notebook（含全部输出）
│   └── build_notebook.py              # Notebook 生成脚手架
├── output/
│   ├── figures/                       # 14 张分析图 (PNG)
│   ├── tables/                        # 14 张明细表 (CSV)
│   ├── models/                        # 训练好的模型 (joblib)
│   ├── data/
│   │   ├── perfume_clean_combined.csv  # BI 一表流（UTF-8-SIG）
│   │   └── perfume_clean_combined.parquet
│   └── report/
│       └── analysis_report.md         # 最终 Markdown 报告
├── run_analysis.py                    # 一键执行入口
├── requirements.txt
└── README.md                          # 本文件
```

---

## 三、快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 一键生成所有图表 + 报告
python run_analysis.py

# 3. 打开主分析 Notebook 查看完整流程
jupyter notebook notebooks/perfume_analysis.ipynb
```

执行完成后，所有产物在 `output/` 目录：

- `output/figures/` —— 11 张分析图
- `output/tables/` —— 10 张 CSV 明细表
- `output/report/analysis_report.md` —— 完整分析报告

---

## 四、分析维度速览

| # | 维度 | 类型 | 文件 |
|---|---|---|---|
| 01 | 数据概览（按性别） | 表 | `01_overview_by_gender.csv` |
| 02 | 价格分布与价位段 | 图 | `02_price_distribution.png` |
| 03 | 销量分布与帕累托集中度 | 图 | `03_sold_distribution.png` |
| 04 | 品牌销售排行榜 (Top 15) | 图 | `04_brand_ranking.png` |
| 05 | 香水类型构成（上架 vs 销量） | 图 | `05_type_composition.png` |
| 06 | 价格 vs 销量（弹性分析） | 图 | `06_price_vs_sold.png` |
| 07 | 男士 vs 女士业务对比 | 图 | `07_gender_comparison.png` |
| 08 | 地理分布（国家 + 美国州） | 图 | `08_geography.png` |
| 09 | 库存健康度（售罄率） | 图 | `09_sellthrough.png` |
| 10 | 容量与每毫升单价 | 图 | `10_volume_economics.png` |
| 11 | 标题关键词词云 | 图 | `11_wordcloud.png` |
| 12 | **销量预测模型评估** | 图 | `12_sales_model_eval.png` |
| 13 | **销量预测特征重要性** | 图 | `13_sales_feature_importance.png` |
| 14 | **自主品牌定价模型** | 图 | `14_pricing_model.png` |

---

## 五、机器学习模型

### 5.1 销量预测模型 — `src.modeling.train_sales_model`

| 项 | 内容 |
|---|---|
| **目标** | `log1p(sold)`，长尾正偏经 log 变换后训练稳定 |
| **算法** | `HistGradientBoostingRegressor`（sklearn 自带 GBDT，原生支持类别 + 缺失） |
| **特征** | 5 数值（price / available / volume_ml / price_per_ml / recency_days）+ 5 类别（brand_top / type_clean / gender / country / brand_tier）|
| **高基数处理** | 品牌列 Top-40 折叠 + Other |
| **评估** | 5-fold CV + 20% Hold-out + Permutation Importance |
| **实测效果** | CV R² (log) ≈ 0.43，Holdout R² ≈ 0.47，MedAE ≈ 60 件 |

### 5.2 自主品牌定价模型 — `src.modeling.train_pricing_model`

| 项 | 内容 |
|---|---|
| **业务问题** | 自主品牌新品该定多少钱？ |
| **目标** | `price`（USD），**不包含价格自身衍生特征** |
| **算法** | 3 个独立**分位数回归 GBDT**（P25 / P50 / P75）+ 行级排序强制单调 |
| **特征** | `brand_tier / type_clean / volume_ml / gender / country` |
| **API** | `modeling.suggest_price(models, brand_tier='Premium', type_clean='Eau de Parfum', gender='Women', volume_ml=100)` → `{'p25': ..., 'p50': ..., 'p75': ...}` |
| **实测效果** | P50 MAE ≈ \$13.7，R² ≈ 0.41，P25-P75 区间命中率 ≈ 41% |

### 5.3 业务调用示例

```python
import joblib
from src.modeling import suggest_price

models = {q: joblib.load(f'output/models/pricing_{q}.joblib') for q in ['p25', 'p50', 'p75']}
suggest_price(
    models,
    brand_tier='Premium',
    type_clean='Eau de Parfum',
    gender='Women',
    volume_ml=100,
)
# → {'p25': 35.4, 'p50': 41.0, 'p75': 49.1}
```

---

## 六、BI 看板就绪的合并数据集

`output/data/perfume_clean_combined.csv` 是男女合并清洗后的标准化总表，**2,000 行 × 27 列**，UTF-8-SIG 编码（Excel / Power BI 直读），同时导出 `.parquet`（保留列类型）。

### 字段分组

| 分组 | 字段 |
|---|---|
| 原始 | brand / title / type / price / sold / available / lastUpdated / item_location |
| 清洗 | brand_clean / type_clean / country / region / last_updated_at |
| 维度 | gender / price_band / brand_tier / sales_tier |
| 度量 | revenue_est / sell_through / price_per_ml / volume_ml / recency_days |
| 标记 | is_us_seller / brand_avg_price / brand_listings |

### 建议搭建的 BI 图表

1. KPI 卡：估算总 GMV / 商品数 / 平均售价 / 平均售罄率
2. 时间趋势（按 `last_updated_at` 月份切片）
3. 品牌 × tier 矩阵热力图（GMV）
4. 性别 × 类型 × 价位段三维下钻
5. 卖家地理 GMV 地图（按 `country` / `region`）
6. 销售梯队漏斗（`sales_tier`：Hero → Strong → Mid → Tail）

---

## 七、核心结论摘要

1. **市场结构**：男士线估算 GMV 约 **\$25.8M**（占比 65%），女士线 **\$13.9M**（35%）；
   男士线靠更高客单价 + 更头部爆款拉动。
2. **极度长尾**：男士前 20% listing 贡献 **88%** 销量，女士 **85%**——头部驱动品类。
3. **价格弹性温和**：log-log 相关系数仅 **-0.15 ~ -0.24**，说明品牌 / 类型 / 文案等非价格因素同样关键。
4. **类型偏好分化**：女士偏 Eau de Parfum（持久 + 高浓度），男士偏 Eau de Toilette（清新 + 日常）。
5. **库存健康度好**：约 **42%** listing 售罄率 ≥ 0.9，但仍存约 3% 长期滞销款。
6. **地理高度集中**：>91% 发货自美国，其中 New Jersey 占绝对 GMV C 位（>\$22M）。

完整结论与商业建议见 [`output/report/analysis_report.md`](output/report/analysis_report.md)。

---

## 八、技术选型

| 模块 | 库 | 说明 |
|---|---|---|
| 数据处理 | `pandas` / `numpy` | DataFrame、向量化运算 |
| 可视化 | `matplotlib` / `seaborn` | 14 张统一风格图，支持中文 |
| 文本挖掘 | `wordcloud` | 标题关键词词云 |
| 机器学习 | `scikit-learn` 1.7+ | HistGradientBoosting + 分位数回归 + Permutation Importance |
| 模型持久化 | `joblib` | 模型序列化 |
| 列存格式 | `pyarrow` (可选) | Parquet 导出 |
| 报告 | Markdown + `to_markdown()` | 表格与图嵌入 |
| Notebook | `jupyter` / `nbformat` | 程序化生成 Notebook |

设计决策：
- **图表后端**用 `Agg`：保证脚本在无显示环境（CI / WSL）也能跑。
- **CJK 字体自动探测**：依次尝试 `Microsoft YaHei / SimHei / Source Han Sans CN`，跨平台兼容。
- **分析层数据保留原列**：清洗后增加 `*_clean` / 派生列而非覆盖原数据，便于回溯。
- **建模不依赖 XGBoost/LightGBM**：选用 sklearn 自带的 `HistGradientBoosting`，性能接近 LightGBM 但零额外依赖，复现性最强。

---

## 九、可拓展方向

- 引入 `lastUpdated` 时间维度做 **季节性 / cohort 分析**；
- 用 NLP 把 title 映射到 *fresh / woody / floral / oriental* 香调标签；
- 用 LightGBM / XGBoost 替换 HistGBM 做对照实验；
- 接入交互式 BI（Streamlit / Plotly Dash）做实时大盘；
- 把 `suggest_price` 封装成 FastAPI 服务，对接 ERP / 选品系统。

---

## 十、数据来源声明

数据来自 Kaggle 公开数据集 *eBay Men's & Women's Perfume Listings*（抓取截止 2024 年 5 月）。
本项目仅作个人学习 / 求职作品集展示用途，不涉及任何商业用途。
#   P e r f u m e - A n a l y s i s  
 