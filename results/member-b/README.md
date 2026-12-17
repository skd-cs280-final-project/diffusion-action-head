# B 闭环评测结果

五个模型 × 六个场景/划分，共 30 组结果；28 组完整，2 组各缺 1 条，有效结果合计 **5008 / 5010**。评测及最终汇总于北京时间 2026-12-17 00:54 完成。

## 结果文件

`closed-loop-results.csv`：30 行，每行对应一个模型在一个场景/划分的结果，含 full、easy、hard 三种统计。

| model_id | 对应模型 |
| --- | --- |
| aerovla_original | 原 AeroVLA |
| diffusion_head_best | 扩散头 best |
| joint_init | 联合训练 step 0 |
| joint_step_001000 | 联合训练 step 1000 |
| joint_final | 联合训练 final |

场景为 TropicalIsland、Carla_Town04、Carla_Town10HD、ModularPark。ModularPark 仅为 B 的 310 条冻结分片，不是全组 958 条任务。

## 字段

- `split / scene`：数据划分与场景；`status` 为 complete（完整）或 partial（缺项）。
- `requested / completed / missing`：计划数、有效完成数、缺失数。
- `full / easy / hard`：全部、参考轨迹长度 ≤250 m、>250 m；各组 `n` 为实际统计分母。
- `SR_pct / OSR_pct / SPL_pct`：百分数；`NE_m`：米。数值直接保留既有指标日志结果，未进行新的汇总或分析。

指标沿用仓库 `utils/metric.py`：NE 是预测末点到参考轨迹终点的三维距离；SPL 使用该实现的参考长度减 20 m 口径。

## 缺失记录

| 模型 | 场景/划分 | 有效/计划 | 缺失 UUID |
| --- | --- | --- | --- |
| joint_init | seen_valset / TropicalIsland | 164/165 | 73c5a5b5-8fe3-4acd-84ad-d899745b455d |
| joint_final | unseen_map_valset / ModularPark | 309/310 | 2701af05-88b3-4fba-9886-a8787ca91c69 |

这两条保存记录不完整，从指标分母中排除；其余有效样本中的导航失败正常计入指标。

运行设置：batch=1，maxWaypoints=200，DDPM 100/10，H=1，history=0，原入口 seed=100。
