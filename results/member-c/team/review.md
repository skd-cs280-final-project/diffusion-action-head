# 跨成员复核记录

2026 年 12 月 27 日，成员 C 在 Codex 辅助下核对了 B 的完整场景材料。详细证据见 [Carla_Town04 复核报告](B-Carla_Town04/README.md)。本页保留 12 月 22 日完成的清单核算，后续以日志和图表复核结果为准。

- 两个划分共 120 个任务，每个模型均有完整记录。按控制台保存行核得 600 次结果，其中 191 次成功，70 次仅 Oracle，339 次其他失败。10 包的 30 个分组与总表一致。
- B 另有两条记录不完整。M2 的已见 TropicalIsland 难例和 M4 的未见地图 ModularPark 易例各缺 1 次。现有记录无法确认输入有问题。详见[缺失记录](B-Carla_Town04/incomplete.csv)。
- A 的 30 包现已纳入[全组 V03](../analysis/figures/V03-ABC/README.md)，全组共 15,023 次有效评测。完整分母见[核对表](B-Carla_Town04/denominators.csv)。

## 12 月 22 日的清单与 TropicalIsland 表格核对

[三人清单核查](manifest-check.csv) 共 22 行，含三个互不重叠的 ModularPark 分片，因此对应 20 个场景划分。逐表校验输入文件与任务单 SHA-256 一致，按 UUID 去重后共 3,005 个任务。A、B、C 分别为 1,002、1,002、1,001 个，易例合计 1,553，难例 1,452。清单用来确定计划范围，不能证明其他成员实际跑完。

抽查 B 的 unseen_object_valset/TropicalIsland。按[原测试清单](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/data/uav_dataset/unseen_object_valset_splits/TropicalIsland.json)的路径提取到 266 个唯一 UUID，和 [B 任务单](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/configs/course/assignments/b.json) 一致。输入 SHA-256 为 `84c1f6704b812a9f5927f8b2b1065148e6b973bd447c0fd8933c0d67ca3b0170`。在 [B 的结果表](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-b/closed-loop-results.csv) 中，五个模型各有一行完整结果，均为 74 易、192 难。

| 模型 ID | 有效 n | 成功数 | 含成功的 Oracle 数 | SR | SPL |
|---|---:|---:|---:|---:|---:|
| aerovla_original | 266 | 162 | 195 | 60.90% | 48.14% |
| diffusion_head_best | 266 | 154 | 210 | 57.89% | 46.29% |
| joint_init | 266 | 165 | 222 | 62.03% | 49.63% |
| joint_step_001000 | 266 | 182 | 226 | 68.42% | 53.91% |
| joint_final | 266 | 159 | 220 | 59.77% | 47.76% |

整数计数按组内有效数和已公布百分数反推，易难两组累加与 full 相符。按人数加权两组 SPL 和 NE，与 full 的差距都低于 0.01 个百分点或 0.01 m。其余 B 表行也已做相同算术核对，见 [逐行结果](B-checks.csv)。当前 B 表摘要与之前留存的公开表一致。
