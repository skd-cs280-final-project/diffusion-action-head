# V03　全组闭环评测的易难对比

**2026 年 12 月 27 日 · 成员 C 汇总 · PARTIAL**

A、B、C 合计 15,023 / 15,025 次有效评测，其中 A 为 5,010 / 5,010，B 为 5,008 / 5,010，C 为 5,005 / 5,005。汇报时使用本图取代早期的 B+C 部分图。两个版本包含相同的 B、C 结果，请勿相加。

[高清 PNG](V03-ABC-partial.png) · [矢量 PDF](V03-ABC-partial.pdf) · [作图表](V03.csv) · [分包统计](V03-runs.csv) · [缺失明细](V03-missing.csv) · [图表登记](visualizations.json) · [来源与校验值](sources.json)

![V03 五模型的易例和难例 SR、SPL 及实际样本数](V03-ABC-partial.png)

**图注**　五个模型的易例导航成功率（SR）均高于难例，难例的路径加权成功率（SPL）均高于易例。两项指标均以百分数表示，越高越好。合并三人负责的 20 个场景划分，覆盖已见、未见物体和未见地图。按未减 20 m 的原参考轨迹三维长度划分，易例 ≤ 250 m，难例 > 250 m。五模型使用同一套正式任务，M1–M4 固定 DDPM 100/10。各组实际分母见图及 [V03.csv](V03.csv)。SPL 含由已舍入分组均值加权的 B 成绩，为近似值。

## 结果

| 模型 | 易例成功数 / 有效数 | 易例 SR | 易例 SPL ≈ | 难例成功数 / 有效数 | 难例 SR | 难例 SPL ≈ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 原 AeroVLA | 680 / 1,553 | 43.79% | 31.81% | 590 / 1,452 | 40.63% | 34.09% |
| M1 扩散头 best | 675 / 1,553 | 43.46% | 31.97% | 579 / 1,452 | 39.88% | 34.44% |
| M2 联合 step 0 | 709 / 1,553 | 45.65% | 33.63% | 620 / 1,451 | 42.73% | 36.46% |
| M3 联合 step 1000 | 669 / 1,553 | 43.08% | 30.89% | 619 / 1,452 | 42.63% | 36.66% |
| M4 联合 final | 651 / 1,552 | 41.95% | 30.70% | 598 / 1,452 | 41.18% | 35.65% |

在各有 1,553 个有效易例的 M0、M1 和 M2 中，M2 比 M0 多成功 29 次，M1 比 M0 少成功 5 次。难例中，M3 的 SPL 约为 36.66%，M2 约为 36.46%，两者的有效任务相差 1 条。这些结果来自一次固定策略评测，场景构成随难度变化，无法单独确定参考长度对成绩的影响。

## 两条缺失如何处理

B 的两条记录缺少完整终止结果。根据 B 的复核包定位 UUID，按任务单和实际分组数确定难度。只从相应模型的该组分母中扣除 1 次，其他模型保留有效记录。完整执行但导航失败的任务仍参与统计。现有证据不足以认定原始样本损坏。

| 模型 | 划分 / 场景 | UUID | B 对应分组 | 全组实际分母 |
| --- | --- | --- | --- | ---: |
| M2 | seen_valset / TropicalIsland | `73c5a5b5-8fe3-4acd-84ad-d899745b455d` | 难例 104 / 105 | 1,451 |
| M4 | unseen_map_valset / ModularPark | `2701af05-88b3-4fba-9886-a8787ca91c69` | 易例 188 / 189 | 1,552 |

## 复算

1. 按 [A 的 30 包提交](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/b41d4af81900819412efe64fcb4d6c96bbf9869f/results/member-a)、[B 的成绩表和复核包](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-b)与 [C 的 50 包结果](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-c)核对版本。三个成员的任务清单、正式输入文件与结果文件的 SHA-256 见 [sources.json](sources.json)。A-30.zip 和 C 本机交付包的逐任务表、闭环成绩表均与对应提交逐字节相同。
2. 对照分配表的 110 个正式运行 ID，逐包核对 `full_n = easy_n + hard_n = completed` 及 `requested = completed + missing`。22 份划分清单对应 20 个场景划分，三个 ModularPark 分片互斥，合计 958 个任务。全部清单共有 3,005 个唯一 UUID，每模型计划 1,553 个易例和 1,452 个难例。15,025 次为五模型的总计划数。
3. 从 A、C 的 `episodes.csv` 按 `run_id` 和 `reference_difficulty` 分组，累加成功标志和逐任务未舍入的 `spl_percent`。B 采用 `closed-loop-results.csv` 的分组成绩，按各组有效数和两位小数 SR 唯一还原整数成功数。B 的 SPL 总量取 `n × 分组 SPL 百分数`，其完整逐任务 SPL 尚不可用。B 的原始表四舍五入到 0.01 个百分点，单由这一步引入的全组 SPL 误差上限为 `0.005 × B_n / n` 个百分点，各组均小于 0.00175 个百分点。
4. [V03-runs.csv](V03-runs.csv) 含每包易、难各 1 行，共 220 行。ModernCityMap 的 5 行难例样本数为 0，指标留空。按 `model` 和 `difficulty` 透视汇总，对 `n`、`success_count`、`SPL_sum_pct` 分别求和。每组计算 `SR_pct = 100 × Σsuccess_count / Σn` 和 `SPL_pct = ΣSPL_sum_pct / Σn`，得到 [V03.csv](V03.csv) 的 10 行。整包 full 行不重复加入，作图值最后保留两位小数。
5. 分别以 SR 和 SPL 作两张分组柱图，横轴为 M0–M4，左易右难，纵轴均从 0 起，柱顶标百分数。图下列出每个模型的两组有效数。导出 3,840 × 2,160 的 300 dpi PNG 及矢量 PDF。B 的两条缺失保留在图注和登记中。
