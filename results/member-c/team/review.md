# 跨成员复核记录

2026-12-22，北京时间。复核执行者为 Codex，代成员 C 作文件核查，未代签个人验收。实际运行使用本机提交 6da042e8。公开材料按 [GitHub 提交 8f62c70c](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/8f62c70c5e3bdaaa2265b1edd39ccd47f9105834/results) 核对，未更新运行仓库。

## 已核对的范围

[三人清单核查](manifest-check.csv) 共 22 行，含三个互不重叠的 ModularPark 分片，因此对应 20 个场景划分。逐表校验输入文件与任务单 SHA-256 一致，按 UUID 去重后共 3,005 个任务。A、B、C 分别为 1,002、1,002、1,001 个，易例合计 1,553，难例 1,452。清单用来确定计划范围，不能证明其他成员实际跑完。

抽查 B 的 unseen_object_valset/TropicalIsland。按[原测试清单](../../../data/uav_dataset/unseen_object_valset_splits/TropicalIsland.json)的路径提取到 266 个唯一 UUID，和 [B 任务单](../../../configs/course/assignments/b.json) 一致。输入 SHA-256 为 `84c1f6704b812a9f5927f8b2b1065148e6b973bd447c0fd8933c0d67ca3b0170`。在 [B 的结果表](../../member-b/closed-loop-results.csv) 中，五个模型各有一行完整结果，均为 74 易、192 难。

| 模型 ID | 有效 n | 成功数 | 含成功的 Oracle 数 | SR | SPL |
|---|---:|---:|---:|---:|---:|
| aerovla_original | 266 | 162 | 195 | 60.90% | 48.14% |
| diffusion_head_best | 266 | 154 | 210 | 57.89% | 46.29% |
| joint_init | 266 | 165 | 222 | 62.03% | 49.63% |
| joint_step_001000 | 266 | 182 | 226 | 68.42% | 53.91% |
| joint_final | 266 | 159 | 220 | 59.77% | 47.76% |

整数计数按组内有效数和已公布百分数反推，易难两组累加与 full 相符。按人数加权两组 SPL 和 NE，与 full 的差距都低于 0.01 个百分点或 0.01 m。其余 B 表行也已做相同算术核对，见 [逐行结果](B-checks.csv)。当前 B 表摘要与之前留存的公开表一致。

## 尚未核验的范围

[B 的公开目录](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/8f62c70c5e3bdaaa2265b1edd39ccd47f9105834/results/member-b) 只有统计表和[结果说明](../../member-b/README.md)。未取得这组五模型的运行命令、逐条结果、原始指标及控制台日志、对应图，无法确认实际运行身份、渲染和起点状态，尚不能签署完整的跨成员复核。B 表的两条不完整保存分别为 M2 的已见 TropicalIsland 难例 73c5a5b5 和 M4 的 ModularPark 易例 2701af05，与本次抽查包分开。

[A 的文档目录](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/8f62c70c5e3bdaaa2265b1edd39ccd47f9105834/docs/team/member-a) 提供离线材料。目前没有可用于本次合并的 A 闭环成绩。已收到的 B+C 有效次数为 10,013，距离全组计划 15,025 还差 5,012 次的记录。不能把未获取的记录视为运行失败。V03 当前范围见[作图表](../analysis/figures/V03.csv)。
