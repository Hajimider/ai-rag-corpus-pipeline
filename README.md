<div align="center">

# ArXiv 多源语料治理与双模式检索评测原型

`ai-rag-corpus-pipeline`

<sub>多源语料治理 · 本地 TF-IDF + TruncatedSVD 128 维稠密表示 · 双模式检索评测原型（无生成式回答 LLM、非神经语义 Embedding）</sub>

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-rag-corpus-pipeline/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-0F3D3E.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18%20%7C%20pgvector%20%2F%20Array-0D9488.svg)](sql/002_pgvector_hnsw.sql)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Pydantic%20v2-4F46E5.svg)](src/corpus/api/app.py)
[![Charts](https://img.shields.io/badge/Portal-Apache%20ECharts%205.5.1-EA580C.svg)](https://hajimider.github.io/ai-rag-corpus-pipeline/)
[![Lint](https://img.shields.io/badge/Lint-Ruff-0284C7.svg)](pyproject.toml)

<p>
  <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">在线静态门户</a> ·
  <a href="#数据背景与治理问题">数据背景</a> ·
  <a href="#实跑结果概览">实跑结果</a> ·
  <a href="#交互门户预览">门户预览</a> ·
  <a href="#流程与统计口径">流程与统计口径</a> ·
  <a href="#数据库适配与增量索引">数据库与索引</a> ·
  <a href="#接口与复现">接口与复现</a>
</p>

</div>

---

## 数据背景与治理问题

本项目是一个**多源语料治理与双模式检索评测原型**（**并非生成式 RAG 应用或企业级语义大模型检索系统**）：项目不接入生成式回答 LLM，稠密向量采用**本地 TF-IDF + TruncatedSVD 128 维降维表示**（非预训练神经语义 Embedding）。项目直接接入两份公开 ArXiv 计算机科学论文快照 CSV（合计 **140.44 MB**、**107,955** 行），建库前即存在两类结构性问题：

1. **跨版本 Schema 漂移**：`arxiv_data.csv`（51,774 行，67.41 MB）使用 `summaries` 列存放摘要，而 `arxiv_data_210930-054931.csv`（56,181 行，73.03 MB）将该字段重命名为 `abstracts`。若直接按列名拼接，会导致超过半数样本的正文缺失。
2. **高比例重复与隐私残留**：两份快照按规范化正文哈希合并后，有 **66,713** 行属于完全重复（精确重复率 **61.80%**）；另有部分摘要内嵌外部 URL、电子邮箱或电话号码，未经脱敏与去重直接切分入库，会造成检索 Top-K 被同一论文的多个副本占据。

针对上述问题，仓库实现了一条可复现的四阶段语料治理流水线、冻结本地降维表示模型（**TF-IDF + TruncatedSVD 128 维**，非神经预训练 Embedding）、PostgreSQL 18 双模式向量存储（`pgvector` HNSW 与数组回退）、增量缓存与版本回滚机制。评测严格区分两条链路：一是在 **240 道冻结派生/合成配对查询**上基于**离线精确余弦点积**对比 `v1_raw` 与 `v2_curated`（**不可外推至开放域真实用户流量**）；二是在**本地 FastAPI 6 组合 10 并发**服务上执行压测（稠密通道采用本地索引精确点积，Hybrid 融合 BM25/RRF；PostgreSQL 18 `pgvector` HNSW 单列用于向量存储与建索引，查询路径由 `tests/test_postgres_integration.py` 验证）。

<p align="center">
  <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">
    <img src="docs/portal_overview.png" alt="01 · 语料治理漏斗与四阶段审计（交互门户主视图）" width="100%" style="height: auto;" />
  </a>
</p>
<p align="center">
  <sub><strong>01 · 语料治理漏斗与四阶段审计（门户主视图）</strong>：左侧常驻存储适配器（<code>pgvector_hnsw</code>）、冻结模型指纹（<code>mdl_200fd35f02268018</code>）与发布快照编号，顶部 5 张 KPI 卡片汇总全量压缩与延迟净变化（论文 <code>107,955 → 41,174</code>、切片 <code>213,212 → 80,478</code>、索引体积 <code>−62.00%</code>、<code>Dup@5 49.25% → 12.75%</code>、10 并发 Hybrid p95 <code>324.8 → 229.9 ms</code>）。主体联动展示四阶段规模漏斗、对数纵轴重复簇分布直方图（<code>41,209</code> 簇，最大簇 <code>14</code> 篇）、Stage 1 双源 Schema 映射与 PII 脱敏明细、Stage 2 MinHash LSH 审计，以及 Stage 3 Q1–Q6 质量规则分位数前后对照。点击图片直达 <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">在线交互门户</a>。</sub>
</p>

---

## 实跑结果概览

以下数字均取自全量快照 `snap_full_f3039dc2f0e61916`（导出文件 [`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)，随机种子 `2026`）：

| 维度 | `v1_raw`（未治理） | `v2_curated`（治理后） | 变化 | 评测口径 |
| --- | ---: | ---: | ---: | --- |
| 论文记录数 | 107,955 | 41,174 | −66,781（压缩 **61.86%**） | 全量治理统计 |
| 切片数（`900` 字符 / `150` 重叠） | 213,212 | 80,478 | −132,734（压缩 **62.25%**） | 全量治理统计 |
| 索引总体积（向量 + BM25 + 元数据） | 418.97 MB | 159.19 MB | −259.78 MB（压缩 **62.00%**） | 本地索引产物 |
| BM25 倒排体积 / 非零项 | 130.96 MB / 16,121,118 | 50.59 MB / 6,075,305 | −61.37% | 本地索引产物 |
| Top-5 重复污染 `Dup@5`（Hybrid） | 49.25% | 12.75% | **−36.50 pp** | 离线 240 题精确余弦 |
| 预设主指标 `Recall@5`（Hybrid） | 84.17% | 83.75% | −0.42 pp（Holm *p* = 1.000） | 离线 240 题精确余弦 |
| `MRR@10` / `NDCG@10`（Hybrid） | 62.21% / 69.70% | 53.99% / 63.53% | −8.22 pp / −6.17 pp（显著下降） | 离线 240 题精确余弦 |
| 并发压测 Hybrid p95 延迟（10 并发） | 324.82 ms | 229.89 ms | **−29.2%** | 本地 FastAPI 精确点积 + BM25/RRF |
| 并发压测 Hybrid 吞吐量（10 并发） | 35.11 RPS | 52.60 RPS | **+49.8%** | 本地 FastAPI 精确点积 + BM25/RRF |
| 并发压测 Dense p95 延迟（10 并发） | 525.72 ms | 158.90 ms | **−69.8%** | 本地 FastAPI 精确点积 |

### 对预设主指标与副作用的如实报告

本项目在运行模型拟合和检索评测之前锁定主假设检验指标为 **Hybrid RRF 通道的 `Recall@5`**（显著性水平 α = 0.05）。实跑结果显示：

- **主假设结论**：`Recall@5` 从 `84.17%` 变为 `83.75%`（Δ = `−0.42 pp`，分层配对 Bootstrap 95% CI `[−4.58, +3.75] pp`，McNemar 精确双侧检验 *p* = `1.000`，Holm 校正 *p* = `1.000`），判定为 **`insufficient_evidence`**，即现有样本不支持“去重后召回率提升”的结论。本文不事后更换主指标。
- **工程与去冗余收益**：治理后 `Dup@5` 下降 **36.50 pp**（95% CI `[−38.25, −34.75] pp`），索引体积下降 **62.00%**，离线评测 Hybrid p95 延迟由 `66.48 ms` 降至 `33.68 ms`（−`32.80 ms`），10 并发压测三路检索延迟均明显缩短、错误率与跨版本串读数均为 `0`。
- **排名指标回落解释**：去重后 `MRR@10`（−`8.22 pp`，Holm *p* = `0.00066`）与 `NDCG@10`（−`6.17 pp`，Holm *p* = `0.00081`）出现统计学显著下降。一个可能的解释是：在未去重索引中，同一目标论文的多个重复切片以更高概率同时挤入 RRF 前列候选池，抬高了首位命中排名，但代价是近半数 Top-5 槽位被重复内容占据（`Dup@5 = 49.25%`）。实际选型需在首位排名密度、上下文去冗余和存储成本之间权衡。
- **样本外推限制**：上述 `240` 道冻结查询为派生/合成评测集，且基于离线精确余弦点积计算，**不能外推代表开放域真实用户查询效果，且本评测与压测均未评估在线 PostgreSQL HNSW 近似查询的延迟或召回率**。

---

## 交互门户预览

在线演示直达：[**https://hajimider.github.io/ai-rag-corpus-pipeline/**](https://hajimider.github.io/ai-rag-corpus-pipeline/)

`scripts/build_portal.py` 将脱敏后的 `artifacts/portal_snapshot.json` 编译为单文件 [`portal/index.html`](portal/index.html)（内联 JSON、清洗 `NaN`/`Infinity` 并转义特殊字符）。页面支持双模运行：直接通过 GitHub Pages 或 `file://` 打开时走离线快照；经 FastAPI 同源托管时自动探测 `GET /healthz`（1,500 ms 超时）并开放实时左右分屏检索对照。上方首屏已展示 **01 · 语料治理漏斗与四阶段审计**，以下依次展示其余三个分析视图：

<table width="100%">
  <tr>
    <td>
      <p><strong>02 · 240 题配对统计检验与诚实假设判定</strong></p>
      <img src="docs/portal_eval.png" alt="02 · 240 题配对统计检验与诚实假设判定" width="100%" style="height: auto;" />
      <p><sub>顶部提供 <code>Hybrid 主实验 (RRF)</code>、<code>Dense 诊断 (SVD-128)</code> 与 <code>BM25 诊断 (词频倒排)</code> 三通道交互切换 Tab，主视图以醒目横幅直接报告 <code>Verdict = insufficient_evidence</code>：预设主指标 <code>Recall@5</code> 为 <code>84.17% → 83.75%</code>（Δ = <code>−0.42 pp</code>，95% Bootstrap CI <code>[−4.58, +3.75] pp</code>，Holm <em>p</em> = <code>1.000</code>），不事后更换主指标，同时并列呈现 <code>Dup@5 −36.50 pp</code>、离线 p95 延迟 <code>66.48 → 33.68 ms</code> 及 <code>MRR@10</code>（<code>−8.22 pp</code>，Holm <em>p</em> = <code>0.00066</code>）/ <code>NDCG@10</code>（<code>−6.17 pp</code>，Holm <em>p</em> = <code>0.00081</code>）显著回落。页面联动六项指标对照柱状图、10,000 次分层配对 Bootstrap 95% 置信区间森林图、4 类 × 60 题分层明细表，以及 McNemar / Wilcoxon 精确检验与 Holm-Bonferroni 校正表。</sub></p>
    </td>
  </tr>
  <tr>
    <td>
      <p><strong>03 · PostgreSQL 18 存储适配与本地 FastAPI 6 组合 10 并发压测</strong></p>
      <img src="docs/portal_benchmark.png" alt="03 · PostgreSQL 18 存储适配与本地 FastAPI 6 组合 10 并发压测" width="100%" style="height: auto;" />
      <p><sub>顶部适配器横幅确认本地快照探测到 <strong>PostgreSQL 18.7</strong> 且已启用 <code>pgvector</code> HNSW 与 <code>pg_trgm</code> 扩展（<code>adapter=pgvector_hnsw</code>、<code>has_vector=true</code>、<code>has_pg_trgm=true</code>、<code>degraded_reason=null</code>，单列用于向量存储与建索引；HNSW 索引查询路径由 <code>tests/test_postgres_integration.py</code> 验证，缺失扩展环境自动回退标准数组表）。10 并发压测图表与明细表运行于本地 FastAPI 服务（稠密通道精确点积，Hybrid 融合 BM25/RRF；100 预热 + 100 实测，错误率 <code>0.0%</code>、串读 <code>0</code>）清晰量化工程收益：<code>dense p95</code> 从 <code>525.72</code> 降至 <code>158.90 ms</code>（<strong>−69.8%</strong>），<code>hybrid p95</code> 从 <code>324.82</code> 降至 <code>229.89 ms</code>（<strong>−29.2%</strong>），吞吐由 <code>35.11</code> 升至 <code>52.60 RPS</code>（<strong>+49.8%</strong>）；底部三张审计卡完整列出模型指纹、索引/BM25 体积与 <code>content_sha256</code> 增量去重编码（<code>161,152</code> 次计算，墓碑 <code>0 / 0</code>）。</sub></p>
    </td>
  </tr>
  <tr>
    <td>
      <p><strong>04 · 双版本检索对比工作台与快照隐私边界审计</strong></p>
      <img src="docs/portal_workbench.png" alt="04 · 双版本检索对比工作台与快照隐私边界审计" width="100%" style="height: auto;" />
      <p><sub>右上角内置 <code>重新探测 API</code> 交互按钮（<code>file://</code> 或静态托管时保持静默离线快照模式，同源 FastAPI 启动后自动解锁 <code>raw</code> / <code>curated</code> 实时并排检索），页面直接给出本地启动命令 <code>rag-corpus serve --host 127.0.0.1 --port 8000</code> 并说明审计中间件仅记录 <code>request_id</code>、版本、模式与耗时，不落盘查询正文。下方左卡对齐 <code>GET /healthz</code>、<code>POST /v1/retrieval/search</code>、<code>GET /v1/corpus/snapshots</code> 与 <code>GET /v1/eval/comparison</code> 四条路由契约；右卡公示脱敏白名单校验元数据（<code>query_set_hash = ff5e3c700d200edf</code>、<code>240 / 240</code> 实体、<code>zero_8gram_overlap = true</code>、<code>no_full_title_leak = true</code>、<code>no_arxiv_id_leak = true</code>、评测耗时 <code>40.01 s</code>）及方法边界声明。</sub></p>
    </td>
  </tr>
</table>

---

## 流程与统计口径

<p align="center">
  <img src="docs/architecture_flow.png" alt="ArXiv 多源语料治理与双模式检索评测原型架构" width="100%" style="height: auto;" />
</p>

### 四阶段语料治理流水线

1. **阶段 1 — 规范化与 PII 脱敏**（输入 `107,955` → 输出 `107,955`，`dropped_docs = 0`）
   - 统一 `summaries` / `abstracts` 字段，执行 LaTeX 符号规范化与可读性/拉丁字符占比检查，四类异常拒收项（`empty_body`、`low_printable_ratio`、`no_letters`、`non_latin_language`）均为 `0`。
   - 识别并替换 URL **10,531** 次（10,342 篇）、电子邮箱 **92** 次（65 篇）、电话 **26** 次（18 篇），合计波及 **10,404** 篇论文。
2. **阶段 2 — 精确哈希与 MinHash LSH 近似去重**（`107,955` → `41,242` → `41,209`）
   - 精确去重移除 **66,713** 篇（去重率 `61.80%`）。
   - 对留存 `41,242` 篇构造 5-gram MinHash 签名（`128` 排列、`16` 带 × `8` 行），产生非平凡桶 `275` 个（最大桶尺寸 `2`，大于 32 篇的超大桶为 `0`），生成候选对 **55** 对。经精确 Jaccard ≥ `4/5`（`0.80`）复核，合并 **33** 对、拒绝 **22** 对。
   - 边界带审计：Jaccard ∈ `[0.75, 0.80)` 8 对、`[0.80, 0.85]` 9 对均全量采样核查；500 篇随机子样本两两穷举中未发现达阈值真重复对（`true_pairs_above_threshold = 0`），召回率记为不可估计（`estimable = false`）。
   - 最终形成 **41,209** 个重复簇，单篇簇 `2,218` 个、双篇簇 `27,046` 个，最大簇含 `14` 篇。
3. **阶段 3 — 六规则质量分布过滤（Q1–Q6）**（`41,209` → `41,174`，剔除 `35` 篇）
   - 独立命中数：`Q1` 字符长度 `[120, 12000]` 命中 **6** 篇、`Q2` 词数 `[30, 2000]` 命中 **16** 篇、`Q3` 字母数字占比 ≥ 0.60 命中 `0`、`Q4` 3-gram 重复率 ≤ 0.30 命中 `0`、`Q5` 标点符号占比 ≤ 0.35 命中 `0`、`Q6` 页脚模板占比 < 0.20 命中 **19** 篇。
   - 按规则优先级做互斥主因归属后剔除 **35** 篇代表文档（`Q1=6`、`Q2=10`、`Q6=19`），波及关联簇成员 **76** 条。
4. **阶段 4 — Unicode 滑窗切片**
   - 统一采用 `unicode_c900_o150_v1`（`chunk_chars = 900`，`overlap = 150`）。`v1_raw` 产出 **213,212** 个切片（硬切 `324` 处，Token 数 `22.56M → 25.35M`）；`v2_curated` 产出 **80,478** 个切片（硬切 `113` 处，Token 数 `8.51M → 9.55M`）。

### 240 题冻结评测集与统计检验

- **评测集防泄漏与来源说明**：在模型训练和治理规则统计之前冻结 `240` 道派生/合成查询（`query_set_hash = ff5e3c700d200edf`），覆盖 `technical_concept`、`cross_version_near_dup`、`noise_template_robustness`、`fine_grained_comparison` 四类各 `60` 题，对应 `240` 个独立实体。三项自动校验均通过：`zero_8gram_overlap = true`、`no_full_title_leak = true`、`no_arxiv_id_leak = true`。该冻结小样本仅用于受控配对比较，不代表开放域真实用户问题分布。
- **指标定义**：单题命中以首次出现的目标实体排名 `r` 计算，重复命中不重复计分；`Dup@5 = (m - unique_entities_in_top_m) / m`，其中 `m = min(5, len(returned))`。
- **检验与校正**：二元命中（`Hit@5`、`Hit@10`）采用精确双侧 McNemar 检验；连续排序指标（`MRR@10`、`NDCG@10`）采用动态规划精确 Wilcoxon 符号秩检验；四项检验统一实施 Holm-Bonferroni 校正；差值区间由 **10,000 次分层配对 Bootstrap**（`PCG64`, `seed = 2026`，诊断通道为 `2,000` 次）估计。
- **单通道探索性诊断**（不参与主假设判定）：
  - `dense`（128 维本地 TF-IDF + SVD）：`Recall@5` `4.17% → 5.83%`（受限于本地降维词袋表征），`Dup@5` `46.83% → 3.83%`（−`43.00 pp`）。
  - `bm25`（`k1=1.2, b=0.75`）：词项查询接近饱和（双方 `Recall@5` 均为 `100.00%`），`Dup@5` `64.83% → 22.67%`（−`42.17 pp`）。

---

## 数据库适配与增量索引

- **冻结本地降维表示（非神经预训练 Embedding）**：`mdl_200fd35f02268018`（`tfidf_truncated_svd_l2`，本地 TF-IDF + TruncatedSVD 128 维稠密表示，词表 `24,617` / 上限 `30,000`，`min_df = 2`，`svd_n_iter = 5`，训练文档 `30,000` 篇，训练时排除全部 240 个评测实体；双视图零向量计数均为 `0`）。
- **PostgreSQL 18 + pgvector HNSW 适配（向量存储与建索引）**：迁移脚本在建表前探测 `vector` 与 `pg_trgm` 扩展。当前本地快照记录环境为 **PostgreSQL 18.7**（`has_vector = true`，`has_pg_trgm = true`，`adapter = pgvector_hnsw`，`degraded_reason = null`），`pgvector` HNSW 与 `pg_trgm` 扩展探测已启用（`vector_cosine_ops, m = 16, ef_construction = 64, ef_search = 100`，[`sql/002_pgvector_hnsw.sql`](sql/002_pgvector_hnsw.sql)）。大批量 `>= 5,000` 条写入采用 `COPY` 暂存与延迟并行建 HNSW 索引策略，**快照发布总耗时 `297.55 s`（`store_publish`，含入库与建索引）**。HNSW 索引查询路径（`search_hnsw`）由 `tests/test_postgres_integration.py` 验证；仓库同时保留 [`sql/003_fallback_array.sql`](sql/003_fallback_array.sql) 作为无 `vector` 扩展环境下的 `DOUBLE PRECISION[]` 数组表自动回退兼容方案。
- **增量缓存与墓碑审计**：入库前对双视图合计 `293,690` 条切片按 `content_sha256` 去重，首轮全量建库仅计算 **161,152** 次嵌入向量（避免 132,538 次重复编码）；首轮全量干净建库墓碑计数为 `raw 0` / `curated 0`。

### 6 组合 10 并发压测结果

测试协议：本地 FastAPI 6 组合 10 并发压测（`/v1/retrieval/search` 加载本地索引，稠密通道精确点积，Hybrid 融合 BM25/RRF；元数据 `adapter = pgvector_hnsw` 仅反映当前仓库存储适配状态），`100` 次预热 + `100` 次实测、`10` 并发、`top_k = 10`、`seed = 2026`，环境 Python `3.10.22` / Windows / `12` 核；全部 6 组合错误率为 `0.0%`，跨版本串读数为 `0`。

| 语料视图 | 检索模式 | p50 (ms) | p95 (ms) | p99 (ms) | 吞吐 (RPS) | 错误率 | 串读数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `dense` | 179.58 | 525.72 | 551.99 | 46.96 | 0.0% | 0 |
| `curated` | `dense` | 132.81 | 158.90 | 176.98 | 74.19 | 0.0% | 0 |
| `raw` | `bm25` | 129.33 | 161.09 | 169.06 | 74.53 | 0.0% | 0 |
| `curated` | `bm25` | 98.42 | 125.29 | 143.27 | 99.46 | 0.0% | 0 |
| `raw` | `hybrid` | 282.47 | 324.82 | 337.30 | 35.11 | 0.0% | 0 |
| `curated` | `hybrid` | 189.94 | 229.89 | 234.54 | 52.60 | 0.0% | 0 |

---

## 接口与复现

### API 路由契约

由 [`src/corpus/api/app.py`](src/corpus/api/app.py) 提供，请求审计中间件仅记录 `request_id`、`corpus_version`、`mode`、HTTP 状态码与响应耗时，不记录查询正文：

| 方法 | 路由 | 参数 | 状态码与返回值 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 无 | `200`/`503`；返回 `release_id`、`adapter`、`model_id`、`index_ready`、`pg_trgm_enabled`、`degraded_reason` |
| `POST` | `/v1/retrieval/search` | `query` (1–1000 字符)、`corpus_version` (`raw`/`curated`)、`mode` (`dense`/`bm25`/`hybrid`)、`top_k` (1–100) | `200`/`422`/`503`；返回排序命中片段、`actual_mode`、`latency_ms` |
| `GET` | `/v1/corpus/snapshots` | `cursor`、`limit` (1–100) | `200`；游标分页返回各快照治理计数、索引体积与回滚状态 |
| `GET` | `/v1/eval/comparison` | `eval_run_id`（可选） | `200`/`202`/`404`；返回配对评测 JSON，运行中返回 `202` |

### 本地运行与验证

```bash
# 1. 安装依赖（可编辑模式）
pip install -r requirements.txt
pip install --no-deps -e .

# 2. 复制环境变量模板（可选配置 PostgreSQL 18 DATABASE_URL；不设置时使用本地仓库存储）
cp .env.example .env

# 3. 探测扩展并执行 SQL 迁移
rag-corpus migrate

# 4. 运行无外部数据的确定性演示（4,000 篇 PCG64 合成语料），或放置 ArXiv CSV 至 data/raw/ 后运行全量
rag-corpus run-all --demo
# rag-corpus run-all --full --verify-idempotency

# 5. 运行 6 组合并发压测并编译交互门户
rag-corpus benchmark --mode demo --warmup 100 --requests 100 --concurrency 10
python scripts/build_portal.py

# 6. 启动 FastAPI 服务（访问 http://127.0.0.1:8000/ 自动启用在线双版对照）
rag-corpus serve --host 127.0.0.1 --port 8000

# 7. 回滚激活快照指针（可选）
# rag-corpus rollback --to <snapshot_id>

# 8. 使用 Docker Compose 拉起 pgvector/pgvector:pg18 + 迁移 + 演示流水线 + API
docker compose up --build

# 9. 代码检查与单元测试（配置 PostgreSQL 18 + pgvector DATABASE_URL 时执行含 search_hnsw 的集成测试；未配置时自动跳过集成测试）
python -m ruff check .
python -m pytest -q
```

### 目录结构

```text
ai-rag-corpus-pipeline/
├── artifacts/                  # 脱敏统计快照、评测报告与压测 JSON/CSV
├── docs/                       # 架构规范与门户实拍截图
├── portal/index.html           # 编译生成的单文件 ECharts 双模门户
├── scripts/build_portal.py     # 纯标准库门户编译脚本
├── sql/                        # PG 18 基础表、pgvector HNSW、数组回退与 pg_trgm 迁移
├── src/corpus/                 # 摄入、四阶段治理、索引、检索、统计评测、API 与 CLI
├── tests/                      # 单元、统计检验、隐私白名单与 PostgreSQL 集成测试
├── compose.yaml                # pgvector/pgvector:pg18 一键编排
└── pyproject.toml              # 项目元数据、依赖与 Ruff/Pytest 配置
```

### 方法边界

- **非生成式 RAG / 非语义大模型检索**：项目不接入生成式回答 LLM，也未使用预训练神经语义 Embedding；稠密通道仅为本地 `TF-IDF + TruncatedSVD` 128 维稠密表示（可解释性强但语义泛化弱，故单通道 `dense Recall@5` 仅 `4.17% → 5.83%`）。
- **检索路径与 HNSW 未评测说明**：离线 240 题配对统计检验与本地 FastAPI 6 组合 10 并发压测均在本地索引上执行精确余弦点积（Hybrid 融合 BM25/RRF）；PostgreSQL 18 `pgvector` HNSW 单列用于向量存储与建索引（查询路径由 `tests/test_postgres_integration.py` 验证）。**本基准未评估在线 HNSW 近似查询的延迟与召回率。**
- **查询集泛化边界**：240 道冻结派生/合成配对查询仅适用于受控前后对照实验，不能外推至开放域真实用户查询流量。
- **假设检验约束**：分类切片与 `dense` / `bm25` 单通道统计属于探索性分析，正式假设判定严格限定于 `hybrid Recall@5`（判定 `insufficient_evidence`），不事后更换主指标。
- **隐私白名单**：`portal_snapshot.json` 导出器强制执行顶层键白名单与嵌套字段/路径/邮箱/实体编号正则拦截，不包含论文原文、查询题干或数据库连接串。
