# 成员 C 的无人机视觉语言导航评测

[实验报告 PDF](P-9901-C.pdf) · [成绩工作簿](P-9901-C.xlsx) · [闭环结果 CSV](closed-loop-results.csv) · [离线结果 CSV](offline/offline.csv) · [图表索引](analysis/visualizations.json)

2026 年 12 月 27 日更新。按[成员 C 任务单](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/docs/team/member_c.md)与[固定协议](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/configs/course/protocol.json)，使用代码版本 [6da042e8](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/6da042e8076b05ef5b8fbf27e5cd311dcfde165c)。本次补充不改变成员 C 的正式成绩。

## 本次补充

- [全组 V03 易难对比](analysis/figures/V03-ABC/README.md)按 110 包、15,023 次有效评测汇总。包含 [A 的 30 包提交](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/b41d4af81900819412efe64fcb4d6c96bbf9869f/results/member-a)，无需再加之前的 25 包。
- [纽约五模型复核包](C-crosscheck-NewYorkCity.zip)含已见与未见物体两个划分的运行日志、指标、逐条索引、轨迹图和双视角关键帧。
- [对 B 的交叉复核](team/B-Carla_Town04/README.md)核对了 Carla_Town04 的 600 条记录、表格和图，并列出另外两条保存不完整的任务。
- [原协议事后补查](evidence/postcheck/README.md)与[历史预检记录](tables/preflight.csv)分列。两者均不参与正式计分。

## 闭环评测

**50 包全部完成，共 5,005 次，缺失 0。** 6 张地图、10 个场景划分、1,001 个唯一任务，五模型按相同清单评测。每模型 537 条易例、464 条难例，参考路径长度不超过 250 m 为易例。ModularPark 仅计 C 的 311 条冻结分片。

| 模型 | 成功数 / 完成数 | SR ↑ | OSR ↑ | SPL ↑ | 参考终点距离 NE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 原 AeroVLA | 356 / 1,001 | 35.56% | 45.85% | 27.83% | 86.27 m |
| M1 扩散头 best | 355 / 1,001 | 35.46% | 46.65% | 28.45% | 86.42 m |
| **M2 联合 step 0** | **386 / 1,001** | **38.56%** | **48.45%** | **30.75%** | **82.20 m** |
| M3 联合 step 1000 | 335 / 1,001 | 33.47% | 46.15% | 26.34% | 86.28 m |
| M4 联合 final | 359 / 1,001 | 35.86% | 47.65% | 28.60% | 87.41 m |

M2 比 M0 多成功 30 次。[逐任务配对](tables/paired-outcomes.csv)中，仅 M2 成功 178 次，仅 M0 成功 148 次。M2 在已见和未见物体划分领先，M0 在未见地图的 C 分片领先。结果描述一次固定协议运行，无法据此判断统计显著性。

- [50 包同列成绩表](closed-loop-results.csv)沿用成员 B 的列名。[模板 JSON](tables/closed.json)和[长表](tables/closed.csv)各含 150 组，full 与 easy、hard 不重复累计。
- [按模型、类别和难度汇总](tables/closed-summary.csv)使用逐任务计数和未舍入的 SPL、NE。原包成绩保留评测脚本的显示精度。[5,005 条任务索引](tables/episodes.csv)包含 UUID、采纳尝试和终止记录。
- [场景成功率](analysis/figures/C-scenes-SR.pdf) · [场景 SPL](analysis/figures/C-scenes-SPL.pdf) · [V03 成员 C 完整图](analysis/figures/V03-C.pdf) · [V03 作图数据](analysis/figures/V03.csv)

![成员 C 的易例和难例表现](analysis/figures/V03-C.png)

## V03 全组难度对比

**全组合计 15,023 / 15,025 次有效结果。** A 完成 5,010 次，B 完成 5,008 次，C 完成 5,005 次。M2 在已见 TropicalIsland 缺一次难例，M4 在 ModularPark 缺一次易例，两个模型各有 3,004 条有效结果。M0、M1、M3 各 3,005 条。两条缺失仅从对应模型的相应组别排除，保存完整的导航失败全部保留。尚无证据认定输入样本损坏。

![三人有效样本的 SR 和 SPL 对比](analysis/figures/V03-ABC/V03-ABC-partial.png)

五模型易例 SR 均高于难例，难例 SPL 均高于易例。SR 按成功次数合并，SPL 按有效样本数加权。B 仅提供已舍入的分组成绩，因此全组 SPL 为近似值。不同难度的场景构成也有差异。

[全组 PDF](analysis/figures/V03-ABC/V03-ABC-partial.pdf) · [作图数据](analysis/figures/V03-ABC/V03.csv) · [分包明细](analysis/figures/V03-ABC/V03-runs.csv) · [缺失证据](team/B-Carla_Town04/incomplete.csv) · [跨成员复核](team/review.md)

请以本次全组图为准。保留的 V03-BC-partial 文件仅供追溯 12 月 22 日的 B+C 阶段结果。

## NewYorkCity 五模型复核

[下载完整场景复核包](C-crosscheck-NewYorkCity.zip) · [场景指标 CSV](analysis/figures/NewYorkCity-metrics.csv) · [矢量图](analysis/figures/NewYorkCity-metrics.pdf) · [两个案例的选取和图注](cases/README.md)

纽约两个划分共有 221 个独立任务，五模型共 1,105 条记录。以下成绩已计入成员 C 的 5,005 次评测。M4 在已见场景成功 34/145 次，M1 在未见物体划分成功 17/76 次，分别是对应划分中最多的。

![纽约五模型的 SR、OSR、SPL 和 NE](analysis/figures/NewYorkCity-metrics.png)

解压后先看 README.md。inputs.csv 列出任务清单，attempts.csv 指向 11 段控制台日志、命令和两份仿真服务日志。episodes.csv 的 outcome_line 和 saved_line 可定位每次终止和保存记录。10 份指标日志和运行包的完整性核查记录位于 runs 目录。files.csv 同时给出原件和公开副本摘要，公开副本仅替换工作区路径前缀。

| M1 选例 | 五模型与参考轨迹 | 前视和下视关键帧 |
| --- | --- | --- |
| 成功 | [V06 成功任务](cases/V06_success.png) | [V07 成功任务](cases/V07_success.png) |
| 未成功 | [V06 失败任务](cases/V06_failure.png) | [V07 失败任务](cases/V07_failure.png) |

两个案例各保留五模型的四个观测时刻，以及前、下视各一张原始图片，共 80 张。帧索引位于复核包中的 keyframes.csv。完整相机序列仍在评测机上。

## 离线评测与案例

[9 个联合训练检查点](offline/README.md)均在同一完整验证集上完成，涉及 761 条轨迹、41,176 帧。初始化时归一化连续动作 MSE 最低，为 0.018028。第 6,000 步 LAND F1 最高，为 92.93%。该检查点未参加五模型闭环。

[案例索引](cases/case-index.csv)按 UUID 顺序为每个场景划分选取 M1 首个成功和首个未成功任务，共 20 个任务、100 条轨迹。纽约两例提供[五模型轨迹与双视角关键帧](cases/README.md)。[图表登记](analysis/visualizations.json)记录来源、选择规则、样本数和导出文件。

## 运行记录与局限

- [运行记录](tables/runs.json)与[52 次进程尝试](tables/runs.csv)保留命令、环境映射及证据路径。单卡 RTX 4090，闭环 batch 1、200 步上限、初始 seed 100。扩散使用 DDPM 100/10，H=1、E=1、history=0，未开展步数对比。离线 batch 2、seed 42。[依赖快照](evidence/environment.freeze)与[离线记录](offline/records/)可供核对。
- [原协议预检](tables/preflight.csv)未完整通过。本机 M0 三条执行完成，第一条垂直位置误差 8.366 m 且有碰撞标志。正式运行前，M1 至 M4 缺本机原流程通过记录。12 月 27 日的独立补查仅记录该时点的运行情况，不能追认为事前验收通过。隔离复位诊断未混入正式成绩。
- [起点告警](tables/anomalies.csv)共 4,867/5,005。位置误差 ≥3 cm、角差 ≥1°、线速度 ≥0.1 m/s、角速度 ≥0.1 rad/s 或碰撞标志任一触发即记录。详见[9 次大偏差](evidence/start-outliers/README.md)、[39 个同起点诊断对照](evidence/before-after.csv)与[14 个资产或参考终点问题](evidence/cases14.csv)。无法确定告警对总体成绩的净影响。
- 首包 M0 纽约已见中断后由 39 条补齐至 145 条。末包 M4 ModularPark 在引擎报错和 RPC 超时后由 72 条补齐至 311 条。两次均未恢复 RNG 状态。完整失败均按原口径保留。
- [50 包核验表](tables/verification-C.csv)列出每包分母、输入与指标日志摘要。完整权重、数据集和其余场景的控制台日志均保留在评测机。表中的 P-9901/、outputs/ 等路径指向评测机的工作区，日志摘要对应原始存档。公开副本已移除本机绝对路径，校验清单见 [SHA256SUMS](SHA256SUMS)。下载整个目录后可在本地打开 [HTML 报告](report.html)。
