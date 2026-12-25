# 成员 A 闭环评测 · 前 25 包

**阶段性结果，A 覆盖 3,325/5,010 次，暂缺 ModularPark。** 截至 2026 年 12 月 25 日，前 25 包均已完成。5 个模型共用 665 个任务，每模型 300 条 easy、365 条 hard。已完成范围内没有缺失或重复记录，15 次预检单独计数。

[25 包成绩 CSV](closed-loop-results.partial.csv) · [逐任务结果](episodes.csv) · [V03 分难度统计](V03-A.partial.csv) · [五模型共同 UUID](common-uuids.csv) · [指标日志索引](metrics-index.csv)

## 五模型表现

| 模型 | 成功数 / 完成数 | SR ↑ | OSR ↑ | SPL ↑ | NE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 原始 AeroVLA | 321 / 665 | 48.27% | 53.83% | 40.03% | 72.38 m |
| M1 扩散头 best | 342 / 665 | 51.43% | 56.09% | 44.07% | 70.50 m |
| M2 联合 step 0 | 358 / 665 | 53.83% | 58.05% | 45.49% | 68.93 m |
| M3 联合 step 1000 | 359 / 665 | 53.98% | 58.35% | 45.43% | 67.07 m |
| M4 联合 final | 320 / 665 | 48.12% | 53.83% | 41.44% | 74.69 m |

本表按同一组 665 条任务计算。SR 和 OSR 按次数统计，OSR 包含成功任务。SPL 和 NE 取逐任务未舍入数值的算术平均。M3 比 M0 多成功 38 条，在本阶段的 SR、OSR 和 NE 上表现最好。M2 的 SPL 最高。

## 覆盖范围

| 包号 | 划分 | 场景 | 每模型任务数 | easy | hard |
| --- | --- | --- | ---: | ---: | ---: |
| 01–05 | unseen_object_valset | Carla_Town07 | 11 | 7 | 4 |
| 06–10 | seen_valset | Carla_Town07 | 60 | 50 | 10 |
| 11–15 | seen_valset | ModernCityMap | 124 | 124 | 0 |
| 16–20 | unseen_object_valset | NYCEnvironmentMegapa | 189 | 38 | 151 |
| 21–25 | seen_valset | NYCEnvironmentMegapa | 281 | 81 | 200 |

[成员 A 任务单](../../docs/team/member_a.md)中还有 [ModularPark 冻结分片](../../configs/course/manifests/a/unseen_map_valset/ModularPark.json)，337 个任务 × 5 个模型共 1,685 次，尚未纳入。详见[范围表](scope.csv)和[本阶段完成清单](progress.json)。前 20 包已经包含在本次汇总中，使用时请勿重复相加。

## 评测与复核

- 运行版本为 [d73b2d3](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/d73b2d3bd15b93b175bd43977dcc43a49ebe9d54)，使用单张 RTX 4090，沿用[课程协议](../../configs/course/protocol.json)和原控制器。batch 为 1，最多 200 步，初始 seed 为 100。扩散模型沿用 DDPM 100/10、H=1、E=1、history=0 和前视、下视双输入。
- 25 行成绩表与[成员 B 的成绩表](../member-b/closed-loop-results.csv)使用相同列名。难度分界为参考路径 250 米，等于 250 米计入 easy。ModernCityMap 没有 hard 样本，表中该组人数为 0，四项成绩留空。NE 按预测末点到参考末点的三维距离计算，SPL 沿用原评分脚本将参考路径长度减去 20 米的方式。
- [第 20 和 22 包的续跑记录](attempts.csv)分别保留 35 条、4 条完整结果，随后补齐 154 条、277 条。两次仿真崩溃后均未恢复随机数状态。正常结束的导航失败计入分母。[缺失清单](missing.csv)仅有表头。
- 3,218 次评测触发起点诊断告警，其中 724 次带首帧碰撞标志。位置误差 ≥ 3 厘米、旋转差 ≥ 1°、线速度 ≥ 0.1 米/秒、角速度 ≥ 0.1 弧度/秒或首帧碰撞任一成立即标记。所有完整结果均保留，告警对指标的影响方向尚未测定。
- [25 份指标文本](metrics/)保留各组的计数、成绩和空组提示，移除了进度条、行尾空白和本机路径前缀。索引的 source_sha256、packaged_sha256 和 published_sha256 分别对应原日志、交付包中的日志副本和本目录的文本。[校验清单](SHA256SUMS)覆盖本目录其他文件。逐任务表中的运行路径指向评测机保留的轨迹和控制台记录。
