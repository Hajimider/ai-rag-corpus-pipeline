<div align="center">

# ArXiv 多源语料治理与双模式检索评测原型

`ai-rag-corpus-pipeline`

<sub>个人专题研究｜公开双版本 ArXiv 10.8 万行元数据语料｜离线非生成式语料治理与检索评测原型（TF-IDF + TruncatedSVD 128 维，非大模型生成式 RAG，未评测在线 HNSW 延迟与召回）</sub>

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-rag-corpus-pipeline/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-0F3D3E.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18%20%7C%20pgvector%20%2F%20Array-0D9488.svg)](sql/002_pgvector_hnsw.sql)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Pydantic%20v2-4F46E5.svg)](src/corpus/api/app.py)
[![Charts](https://img.shields.io/badge/Portal-Apache%20ECharts%205.5.1-EA580C.svg)](https://hajimider.github.io/ai-rag-corpus-pipeline/)
[![Tests](https://img.shields.io/badge/Tests-26%20collected%20(25%20unit%20%2B%201%20PG)-0284C7.svg)](tests/)
[![Lint](https://img.shields.io/badge/Lint-Ruff-0284C7.svg)](pyproject.toml)

<p>
  <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">在线静态门户</a> ·
  <a href="#业务痛点与选型决策">业务与选型</a> ·
  <a href="#去重阈值切块敏感性与失效边界">失效边界复盘</a> ·
  <a href="#内容运营复核与评审交付物">运营复核交付物</a> ·
  <a href="#交互门户预览">门户预览</a> ·
  <a href="#流程与统计口径">流程与统计口径</a> ·
  <a href="#数据库适配与增量索引">数据库与压测</a> ·
  <a href="#接口与复现">接口与复现</a>
</p>

</div>

---

个人专题研究｜公开双版本 ArXiv 10.8 万行元数据语料｜离线非生成式语料治理与检索评测原型（TF-IDF + TruncatedSVD 128 维，非大模型生成式 RAG，未评测在线 HNSW 延迟与召回）。

---

## 业务痛点与选型决策

### 核心业务痛点与 KPI 口径（面向搜索质量工程与知识库内容运营团队）

1. **多版本快照 Schema 漂移与重复膨胀**：两份公开 ArXiv 计算机科学论文快照 CSV（合计 **140.44 MB**、**107,955** 行）正文列名不一致（`arxiv_data.csv` 51,774 行用 `summaries`，`arxiv_data_210930-054931.csv` 56,181 行用 `abstracts`），合并后 **66,713** 行精确重复（**61.80%**），且部分摘要残留 URL、邮箱与电话，直接入库会拖垮索引体积与重建成本。
2. **Top-K 重复污染挤压有效上下文**：未治理索引中近半数 Hybrid Top-5 槽位被同一论文的多个副本占据（`Dup@5 = 49.25%`），降低搜索结果信息密度并放大下游人工筛查或上下文装配开销。
3. **过度去重与粗切块反伤排序质量**：若为追求压缩率盲目启用激进低维向量余弦去重或过粗切块，会导致不同论文误合并与局部信号稀释，引发召回与排序指标断崖下滑。

- **北极星目标指标（暂无真实流量回传）**：下游问答/搜索用户任务解决率、知识库存储与算力总成本。本原型不接入线上用户日志，不伪造业务点击或转化数据。
- **技术代理指标（当前可复现）**：文档/切片/索引压缩率、`Dup@5`、事前锁定主指标 Hybrid `Recall@5`、排序诊断 `MRR@5/10` 与 `NDCG@5/10`，以及本地 FastAPI 10 并发延迟与 `store_publish` 发布耗时。

### 全量治理收益与排序副作用（`full_corpus_107955`）

以下数字均取自全量快照 `snap_full_f3039dc2f0e61916`（[`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)，随机种子 `2026`，240 道公共元数据派生/合成查询，**离线精确余弦点积 + BM25/RRF**）：

| 决策维度 | `v1_raw`（未治理） | `v2_curated`（治理后） | 变化 / 统计判定 | 评测口径 |
| --- | ---: | ---: | --- | --- |
| 论文记录数 | 107,955 | 41,174 | −66,781（压缩 **61.86%**） | 全量治理统计 |
| 切片数（`900` 字符 / `150` 重叠） | 213,212 | 80,478 | −132,734（压缩 **62.25%**） | 全量治理统计 |
| 索引总体积（向量 + BM25 + 元数据） | 418.97 MB<br><sub>（399.56 MiB）</sub> | 159.19 MB<br><sub>（151.81 MiB）</sub> | −259.78 MB（压缩 **62.00%**） | 本地索引产物 |
| BM25 倒排体积 / 非零项 | 130.96 MB / 16,121,118 | 50.59 MB / 6,075,305 | **−61.37%** | 本地索引产物 |
| Top-5 重复污染 `Dup@5`（Hybrid） | 49.25% | 12.75% | **−36.50 pp**（95% CI `[−38.25, −34.75] pp`） | 离线 240 题精确余弦 |
| **预设主指标 `Recall@5`（Hybrid）** | 84.17% | 83.75% | −0.42 pp（Holm *p* = `1.000`，**`insufficient_evidence`**） | 离线 240 题精确余弦 |
| `MRR@5` / `NDCG@5`（Hybrid） | 60.94% / 66.77% | 52.69% / 60.41% | **−8.25 pp / −6.37 pp** | 离线 240 题精确余弦 |
| `MRR@10` / `NDCG@10`（Hybrid） | 62.21% / 69.70% | 53.99% / 63.53% | **−8.22 pp / −6.17 pp**（显著下降，Holm *p* = `0.00066 / 0.00081`） | 离线 240 题精确余弦 |
| 并发压测 Dense / Hybrid p95（10 并发） | 525.72 / 324.82 ms | 158.90 / 229.89 ms | **−69.8% / −29.2%** | 本地 FastAPI 精确点积 + BM25/RRF |
| 并发压测 Hybrid 吞吐量（10 并发） | 35.11 RPS | 52.60 RPS | **+49.8%** | 本地 FastAPI 精确点积 + BM25/RRF |
| PG18 `store_publish` 发布耗时 | — | 297.55 s | 含入库与 pgvector HNSW 建索引 | `search_hnsw` 仅集成测试验证 |

**主指标与权衡结论**：在运行模型拟合和检索评测之前，项目锁定主假设检验指标为 **Hybrid RRF 通道的 `Recall@5`**（α = 0.05）。实跑 Δ = `−0.42 pp`（分层配对 Bootstrap 95% CI `[−4.58, +3.75] pp`，McNemar 精确双侧检验 *p* = `1.000`），判定为 **`insufficient_evidence`**，即不支持“去重后召回率提升”，本文不事后更换主指标。确定性收益在于索引体积下降 **62.00%**、`Dup@5` 下降 **36.50 pp**、离线 Hybrid p95 由 `66.48` 降至 `33.68 ms`（−`32.80 ms`）以及并发服务延迟明显下降；代价是 `MRR@10` / `NDCG@10` 显著回落（未去重索引中同一论文的多个重复切片抬高了首位命中密度，却以近半数 Top-5 槽位重复为代价）。**工程选型需在首位排名密度、上下文去冗余与存储成本之间显式权衡。**

---

## 去重阈值、切块敏感性与失效边界

为避免将单点配置误读为全局最优，项目在真实 ArXiv 语料分层抽取的 **`12,000` 行切片**（`real_arxiv_stratified_12000_slice`，独立于全量 `107,955` 锚点）上执行了去重阈值与切块粒度敏感性扫描（完整数据见 [`reports/corpus_governance_tradeoff_report.md`](reports/corpus_governance_tradeoff_report.md) 与 [`artifacts/governance_sensitivity_tradeoffs.csv`](artifacts/governance_sensitivity_tradeoffs.csv)）：

### 关键安全带与失效区（12k 分层切片）

| 实验维度 | 关键策略 / 档位 | 保留切片 | 索引 MB（相对 raw） | `Dup@5` | `Recall@5`（Δ vs raw） | `MRR@5` | `NDCG@5`（Δ vs raw） | 决策含义 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 基线 | `raw_no_dedup`（`900/150`） | 23,738 | 45.18（`+0.00%`） | 33.00% | 85.00%（`+0.00 pp`） | 58.67% | 65.30%（`+0.00 pp`） | 未治理基准 |
| 安全词面带 | `exact_dedup_only` → `exact_plus_lsh_j0.75` | 20,343 → 20,275 | 38.83 → 38.70（`−14.05% → −14.33%`） | **15.00% → 14.75%** | 稳在 **82.50%**（`−2.50 pp`） | 50.77% → 50.53% | 58.72% → 58.54%（`−6.58 → −6.76 pp`） | **精确去重驱动主收益；LSH `0.95→0.75` 平滑可控** |
| **激进语义去重失效区** | `aggressive_svd_cosine_0.85_overdedup` | 18,615 | 35.61（`−21.17%`） | 14.00% | **73.75%**（**`−11.25 pp`**） | 45.44% | 52.53%（**`−12.77 pp`**） | 密集主题误合并，禁用 |
| **激进语义去重失效区** | `aggressive_svd_cosine_0.80_overdedup` | 15,392 | 29.56（`−34.58%`） | 13.50% | **56.67%**（**`−28.33 pp`**） | 35.79% | 40.99%（**`−24.32 pp`**） | **断崖式失效，严禁硬去重** |
| 细切块反弹 | `j0.80` + `chunk_128w`（`550/100`） | 34,055 | **51.01**（**`+12.90%`**） | **19.92%** | 83.33%（`−1.67 pp`） | 51.72% | 59.60%（`−5.70 pp`） | 体积反增且同文重复上升 |
| **生产推荐档** | `j0.80` + `chunk_256w_default`（`900/150`） | 20,277 | **38.70**（**`−14.33%`**） | 14.75% | **82.50%**（`−2.50 pp`） | 50.53% | 58.54%（`−6.76 pp`） | 存储、去冗余与召回折中 |
| **粗切块失效区** | `j0.80` + `chunk_512w`（`1800/250`） | 10,645 | 28.47（`−36.97%`） | 1.50% | **72.92%**（**`−12.08 pp`**） | **41.32%**（`−17.35 pp`） | 49.11%（`−16.19 pp`） | 粗切块稀释局部匹配，慎用 |

### 分层表现与重点回归子集（全量 `v2_curated` vs `v1_raw`）

- **按评测类别**（各 `60` 题）：`noise_template_robustness` 提升 **`+10.00 pp`** `Recall@5` 与 **`+0.64 pp`** `NDCG@5`；`fine_grained_comparison` `−1.67 pp` `Recall@5`；`technical_concept` 与 `cross_version_near_dup` 各降 **`−5.00 pp`** `Recall@5`。
- **按主学科**：`cs.CV`（`117` 题）**`+3.42 pp`** `Recall@5`、`cs.LG`（`109` 题）**`−4.59 pp`**、`stat.ML`（`14` 题）**`+0.00 pp`**。后续迭代与上线回归需优先关注 `cs.LG` 与技术概念/跨版本近似重复题型。

---

## 内容运营复核与评审交付物

| 交付物 | 内容与用途 |
| --- | --- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | **业务评审备忘录**：BRD、KPI 分层、240 题标注规范与防泄露核验、全量与 12k 敏感性复盘、选型建议，以及灰度切换/监控/快照回滚**设计稿（未真实上线）** |
| [`reports/corpus_governance_tradeoff_report.md`](reports/corpus_governance_tradeoff_report.md) | **去重阈值与切块权衡报告**：完整阈值扫描、切块粒度矩阵、查询来源审计与分层指标明细 |
| [`artifacts/governance_sensitivity_tradeoffs.csv`](artifacts/governance_sensitivity_tradeoffs.csv) | **敏感性评测机器可读表**：22 行覆盖全量锚点、12k 扫描与类别/学科分层指标 |
| [`artifacts/content_ops_review_queue_sample.csv`](artifacts/content_ops_review_queue_sample.csv) | **内容运营复核队列（63 条真实抽样）**：`25 near_dup_merged`、`25` 阶段三质量丢弃（`6 Q1 / 10 Q2 / 9 Q6`）、`12` 高频精确去重（簇大小 `10–14`）、`1` 边界保留未合并（`J=0.7643`）；预留 4 个必回传闭环字段（`ops_reviewer_verdict`、`false_merge_flag`、`restore_to_index_flag`、`review_notes`） |

---

## 交互门户预览

在线演示直达：[**https://hajimider.github.io/ai-rag-corpus-pipeline/**](https://hajimider.github.io/ai-rag-corpus-pipeline/)

`scripts/build_portal.py` 将脱敏后的 `artifacts/portal_snapshot.json` 编译为单文件 [`portal/index.html`](portal/index.html)（内联 JSON、清洗 `NaN`/`Infinity` 并转义特殊字符）。页面支持双模运行：直接通过 GitHub Pages 或 `file://` 打开时走离线快照；经 FastAPI 同源托管时自动探测 `GET /healthz`（1,500 ms 超时）并开放实时左右分屏检索对照。

<p align="center">
  <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">
    <img src="docs/portal_overview.png" alt="01 · 语料治理漏斗与四阶段审计（交互门户主视图）" width="100%" style="height: auto;" />
  </a>
</p>
<p align="center">
  <sub><strong>01 · 语料治理漏斗与四阶段审计（门户主视图）</strong>：左侧常驻存储适配器（<code>pgvector_hnsw</code>）、冻结模型指纹（<code>mdl_200fd35f02268018</code>）与发布快照编号，顶部 5 张 KPI 卡片汇总全量压缩与延迟净变化（论文 <code>107,955 → 41,174</code>、切片 <code>213,212 → 80,478</code>、索引体积 <code>−62.00%</code>、<code>Dup@5 49.25% → 12.75%</code>、10 并发 Hybrid p95 <code>324.8 → 229.9 ms</code>）。主体联动展示四阶段规模漏斗、对数纵轴重复簇分布直方图（<code>41,209</code> 簇，最大簇 <code>14</code> 篇）、Stage 1 双源 Schema 映射与 PII 脱敏明细、Stage 2 MinHash LSH 审计，以及 Stage 3 Q1–Q6 质量规则分位数前后对照。点击图片直达 <a href="https://hajimider.github.io/ai-rag-corpus-pipeline/">在线交互门户</a>。</sub>
</p>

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

- **评测集防泄漏与来源说明**：在模型训练和治理规则统计之前冻结 `240` 道公共元数据派生/合成查询（`query_set_hash = ff5e3c700d200edf`，策略 `approved_deterministic_fact_card_v1`），覆盖 `technical_concept`、`cross_version_near_dup`、`noise_template_robustness`、`fine_grained_comparison` 四类各 `60` 题，对应 `240` 个独立实体。三项自动校验均通过：`zero_8gram_overlap = true`、`no_full_title_leak = true`、`no_arxiv_id_leak = true`。该冻结小样本仅用于受控配对比较，不代表开放域真实用户问题分布。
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

# 9. 代码检查与测试（共收集 26 个测试：25 个离线单测 + 1 个含 search_hnsw 的 PG 集成测试，未配置 DATABASE_URL 时自动跳过集成测试）
python -m ruff check .
python -m pytest -q
```

### 目录结构

```text
ai-rag-corpus-pipeline/
├── artifacts/                  # 脱敏统计快照、评测报告、压测 JSON、敏感性 CSV 与运营复核队列 CSV
├── docs/                       # 业务评审备忘录、架构规范与门户实拍截图
├── portal/index.html           # 编译生成的单文件 ECharts 双模门户
├── reports/                    # 去重阈值与切块权衡审计报告
├── scripts/                    # 门户编译与治理敏感性审计脚本
├── sql/                        # PG 18 基础表、pgvector HNSW、数组回退与 pg_trgm 迁移
├── src/corpus/                 # 摄入、四阶段治理、索引、检索、统计评测、治理权衡分析、API 与 CLI
├── tests/                      # 单元、统计检验、隐私白名单、权衡审计与 PostgreSQL 集成测试
├── compose.yaml                # pgvector/pgvector:pg18 一键编排
└── pyproject.toml              # 项目元数据、依赖与 Ruff/Pytest 配置
```

### 方法边界

- **非生成式 RAG / 非语义大模型检索**：项目不接入生成式回答 LLM，也未使用预训练神经语义 Embedding；稠密通道仅为本地 `TF-IDF + TruncatedSVD` 128 维稠密表示（可解释性强但语义泛化弱，故单通道 `dense Recall@5` 仅 `4.17% → 5.83%`）。
- **检索路径与 HNSW 未评测说明**：离线 240 题配对统计检验与本地 FastAPI 6 组合 10 并发压测均在本地索引上执行精确余弦点积（Hybrid 融合 BM25/RRF）；PostgreSQL 18 `pgvector` HNSW 单列用于向量存储与建索引（查询路径由 `tests/test_postgres_integration.py` 验证）。**本基准未评估在线 HNSW 近似查询的延迟与召回率。**
- **查询集泛化边界**：240 道冻结公共元数据派生/合成配对查询仅适用于受控前后对照实验，不是真实用户查询日志，不能外推至开放域真实流量。
- **假设检验约束**：分类切片与 `dense` / `bm25` 单通道统计属于探索性分析，正式假设判定严格限定于 `hybrid Recall@5`（判定 `insufficient_evidence`），不事后更换主指标。
- **隐私白名单**：`portal_snapshot.json` 导出器强制执行顶层键白名单与嵌套字段/路径/邮箱/实体编号正则拦截，不包含论文原文、查询题干或数据库连接串。
