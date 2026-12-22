# 成员 C 的无人机视觉语言导航评测

[实验报告 PDF](P-9901-C.pdf) · [成绩工作簿](P-9901-C.xlsx) · [闭环结果 CSV](closed-loop-results.csv) · [离线结果 CSV](offline/offline.csv) · [图表索引](analysis/visualizations.json)

2026 年 12 月 22 日整理。按[成员 C 任务单](../../docs/team/member_c.md)与[固定协议](../../configs/course/protocol.json)，使用代码版本 [6da042e8](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/6da042e8076b05ef5b8fbf27e5cd311dcfde165c)。本次提交只包含评测结果、证据索引和分析。

## 闭环评测

**50 包全部完成，共 5,005 次，缺失 0。** 6 张地图、10 个场景划分、1,001 个唯一任务，五模型按相同清单评测。每模型 537 条易例、464 条难例，参考路径长度不超过 250 m 为易例。ModularPark 仅计 C 的 311 条冻结分片。

| 模型 | 成功数 / 完成数 | SR ↑ | OSR ↑ | SPL ↑ | 参考终点距离 NE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 原 AeroVLA | 356 / 1,001 | 35.56% | 45.85% | 27.83% | 86.27 m |
| M1 扩散头 best | 355 / 1,001 | 35.46% | 46.65% | 28.45% | 86.42 m |
| **M2 联合 step 0** | **386 / 1,001** | **38.56%** | **48.45%** | **30.75%** | **82.20 m** |
| M3 联合 step 1000 | 335 / 1,001 | 33.47% | 46.15% | 26.34% | 86.28 m |
| M4 联合 final | 359 / 1,001 | 35.86% | 47.65% | 28.60% | 87.41 m |

M2 相较 M0 多完成 30 个任务。[逐任务配对](tables/paired-outcomes.csv)中，仅 M2 成功 178 次，仅 M0 成功 148 次。M2 在已见和未见物体划分领先，M0 在未见地图的 C 分片领先。结果描述一次固定协议运行，无法据此判断统计显著性。

- [50 包同列成绩表](closed-loop-results.csv)沿用成员 B 的列名。[模板 JSON](tables/closed.json)和[长表](tables/closed.csv)各含 150 组，full 与 easy、hard 不重复累计。
- [按模型、类别和难度汇总](tables/closed-summary.csv)使用逐任务计数和未舍入的 SPL、NE。原包成绩保留评测脚本的显示精度。[5,005 条任务索引](tables/episodes.csv)包含 UUID、采纳尝试和终止记录。
- [场景成功率](analysis/figures/C-scenes-SR.pdf) · [场景 SPL](analysis/figures/C-scenes-SPL.pdf) · [V03 成员 C 完整图](analysis/figures/V03-C.pdf) · [V03 作图数据](analysis/figures/V03.csv)

![成员 C 的易例和难例表现](analysis/figures/V03-C.png)

[全组 V03 暂为 B+C 部分汇总](analysis/figures/V03-BC-partial.pdf)。截至本次整理可用 10,013/15,025 次，尚未取得 A 的闭环表，B 缺 M2 难例和 M4 易例各 1 次。SR 按整数计数汇总，B 已舍入的 SPL 与 C 全精度均值按有效分母加权，合并值为近似值。见[跨成员核查范围](team/review.md)。

## 离线评测与案例

[9 个联合训练检查点](offline/README.md)均在同一完整验证集上完成，涉及 761 条轨迹、41,176 帧。初始化时归一化连续动作 MSE 最低，为 0.018028。第 6,000 步 LAND F1 最高，为 92.93%。该检查点未参加五模型闭环。

[案例索引](cases/case-index.csv)按 UUID 顺序为每个场景划分选取 M1 首个成功和首个未成功任务，共 20 个任务、100 条轨迹。纽约两例提供[五模型轨迹与双视角关键帧](cases/README.md)。[图表登记](analysis/visualizations.json)记录来源、选择规则、样本数和导出文件。

## 运行记录与局限

- [运行记录](tables/runs.json)与[52 次进程尝试](tables/runs.csv)保留命令、环境映射及证据路径。单卡 RTX 4090，闭环 batch 1、200 步上限、初始 seed 100。扩散使用 DDPM 100/10，H=1、E=1、history=0，未开展步数对比。离线 batch 2、seed 42。[依赖快照](evidence/environment.freeze)与[离线记录](offline/records/)可供核对。
- [原协议预检](tables/preflight.csv)未完整通过。本机 M0 三条执行完成，第一条垂直位置误差 8.366 m 且有碰撞标志。M1–M4 缺本机原流程通过记录。隔离复位诊断未混入正式成绩。
- [起点告警](tables/anomalies.csv)共 4,867/5,005。位置误差 ≥3 cm、角差 ≥1°、线速度 ≥0.1 m/s、角速度 ≥0.1 rad/s 或碰撞标志任一触发即记录。详见[9 次大偏差](evidence/start-outliers/README.md)、[39 个同起点诊断对照](evidence/before-after.csv)与[14 个资产或参考终点问题](evidence/cases14.csv)。无法确定告警对总体成绩的净影响。
- 首包 M0 纽约已见中断后由 39 条补齐至 145 条。末包 M4 ModularPark 在引擎报错和 RPC 超时后由 72 条补齐至 311 条。两次均未恢复 RNG 状态。完整失败均按原口径保留。
- 本目录不含模型、原始图像集、完整飞行轨迹或控制台日志。表中的 P-9901/、outputs/ 等路径指向评测机的工作区，日志摘要对应原始存档。公开副本已移除本机绝对路径，校验清单见 [SHA256SUMS](SHA256SUMS)。下载整个目录后可在本地打开 [HTML 报告](report.html)。
