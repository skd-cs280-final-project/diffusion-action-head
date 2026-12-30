# 成员 A 闭环评测

[综合报告与图表](report/README.md) · [V01 全组对比](report/analysis/figures/V01.png) · [纽约案例](report/analysis/figures/V06-details.csv) · [完整下载](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/member-a-results-v1/CS280-A-complete-materials.zip)

**30 包、5,010 次正式评测均已核验，缺失 0 次，重复 0 次。** 五个模型各评测相同的 1,002 个任务，其中 easy 520 个、hard 482 个。结果已包含前 25 包和 ModularPark 的 5 包。汇总时只需使用这一版，15 次预检未计入正式成绩。

[30 包成绩表](closed-loop-results.csv) · [V03 分难度统计](V03-A.csv) · [逐任务结果](episodes.csv) · [五模型共同 UUID](common-uuids.csv) · [指标日志索引](metrics-index.csv)

## 五模型全量成绩

| 模型 | 成功数 / 完成数 | SR ↑ | OSR ↑ | SPL ↑ | NE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 原始 AeroVLA | 462 / 1,002 | 46.11% | 54.99% | 36.91% | 67.81 m |
| M1 扩散头 best | 455 / 1,002 | 45.41% | 55.39% | 37.03% | 66.92 m |
| M2 联合 step 0 | 475 / 1,002 | 47.41% | 55.99% | 38.55% | 67.46 m |
| M3 联合 step 1000 | 474 / 1,002 | 47.31% | 56.19% | 38.37% | 64.47 m |
| M4 联合 final | 444 / 1,002 | 44.31% | 53.79% | 36.49% | 69.79 m |

M2 的 SR 和 SPL 最高，成功数比 M3 多 1 次。M3 的 OSR 最高，NE 最低。SR 和 OSR 按任务计数，OSR 包含成功任务。SPL 和 NE 按逐任务未舍入值取算术平均，各场景按实际任务数加权。

## ModularPark 成绩

[成员 A 的冻结分片](../../configs/course/manifests/a/unseen_map_valset/ModularPark.json)包含 337 个任务，五个模型共完成 1,685 次评测。M0 在这组任务上的 SR 为 41.84%，在五个模型中最高。

| 模型 | 成功数 / 完成数 | SR ↑ | OSR ↑ | SPL ↑ | NE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 原始 AeroVLA | 141 / 337 | 41.84% | 57.27% | 30.74% | 58.79 m |
| M1 扩散头 best | 113 / 337 | 33.53% | 54.01% | 23.15% | 59.85 m |
| M2 联合 step 0 | 117 / 337 | 34.72% | 51.93% | 24.87% | 64.56 m |
| M3 联合 step 1000 | 115 / 337 | 34.12% | 51.93% | 24.43% | 59.34 m |
| M4 联合 final | 124 / 337 | 36.80% | 53.71% | 26.72% | 60.14 m |

## 覆盖范围

| 包号 | 划分 | 场景 | 每模型任务数 | easy | hard |
| --- | --- | --- | ---: | ---: | ---: |
| 01–05 | unseen_object_valset | Carla_Town07 | 11 | 7 | 4 |
| 06–10 | seen_valset | Carla_Town07 | 60 | 50 | 10 |
| 11–15 | seen_valset | ModernCityMap | 124 | 124 | 0 |
| 16–20 | unseen_object_valset | NYCEnvironmentMegapa | 189 | 38 | 151 |
| 21–25 | seen_valset | NYCEnvironmentMegapa | 281 | 81 | 200 |
| 26–30 | unseen_map_valset | ModularPark | 337 | 220 | 117 |
| 合计 | | | 1,002 | 520 | 482 |

[成员 A 任务单](../../docs/team/member_a.md) · [范围表](scope.csv) · [完成清单](progress.json) · [缺失清单](missing.csv)

## 评测与复核

- 运行版本为 [d73b2d3](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/d73b2d3bd15b93b175bd43977dcc43a49ebe9d54)，使用单张 RTX 4090，沿用[课程协议](../../configs/course/protocol.json)和原控制器。batch 为 1，最多 200 步，初始 seed 为 100。扩散模型沿用 DDPM 100/10、H=1、E=1、history=0 和前视、下视双输入。
- 30 行成绩表与[成员 B 的成绩表](../member-b/closed-loop-results.csv)使用相同列名。参考路径长度不超过 250 米计入 easy。ModernCityMap 没有 hard 样本，表中该组样本数为 0，四项成绩留空。NE 为预测末点到参考末点的三维距离。SPL 沿用原评分脚本将参考路径长度减去 20 米的方式。
- [第 20、22 和 27 包的续跑记录](attempts.csv)分别保留 35、4 和 35 条完整结果，随后补齐 154、277 和 302 条。三次仿真中断后均未恢复随机数状态。正常结束的导航失败计入分母。
- 4,882 次评测触发起点诊断告警，其中 777 次带首帧碰撞标志。位置误差 ≥ 3 厘米、旋转差 ≥ 1°、线速度 ≥ 0.1 米/秒、角速度 ≥ 0.1 弧度/秒或首帧碰撞任一成立即标记。所有完整结果均保留，告警对指标的影响方向尚未测定。
- [30 份指标文本](metrics/)保留各组的计数、成绩和空组提示，移除了进度条、行尾空白和本机路径前缀。索引的 source_sha256、packaged_sha256 和 published_sha256 分别对应原日志、交付包中的日志副本和本目录的文本。[校验清单](SHA256SUMS)覆盖本目录其他文件。逐任务表中的运行路径指向评测机保留的轨迹和控制台记录。

## 补充材料与统计范围

纽约两条正式任务的五模型轨迹、双视角关键帧以及 15 条独立预检已收录在[综合报告](report/README.md)。预检记录未并入正式成绩。V01 使用全组 15,023 / 15,025 次有效记录。V04 有 17 / 25 个联合检查点符合全量验证口径，B 的 8 个固定 512 帧监控结果单独展示。
