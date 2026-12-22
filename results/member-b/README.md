# B 闭环评测结果

五个模型 × 六个场景/划分，共 30 组结果；28 组完整，2 组各缺 1 条，有效结果合计 **5008 / 5010**。评测及最终汇总于北京时间 2026-12-17 00:54 完成。

## 结果文件

`closed-loop-results.csv`：30 行，每行对应一个模型在一个场景/划分的结果，含 full、easy、hard 三种统计。

[B闭环评测结果.xlsx](B闭环评测结果.xlsx)：便于直接查看的 Excel，按全部结果、Easy、Hard 分表。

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

## 补充交叉复核材料（2026-12-22）

- [closed-loop-overview.png](closed-loop-overview.png)：全部 **30 组**结果的 SR/SPL 总览；两组 partial 用红框和星号注明实际分母。
- [B-crosscheck-Carla_Town04.zip](B-crosscheck-Carla_Town04.zip)：简洁复核包，约 **1.40 MB**，含五模型日志、场景指标及成功/失败案例的作图数据。

**完整场景范围**：Carla_Town04 的 seen_valset 106 个任务、unseen_object_valset 14 个任务，五模型各 120 条，共 **600 条完整结果**。这是原始日志复核子集；原 CSV 仍覆盖全部 30 组、5008/5010 条有效结果。

五个模型的原始运行日志按来源文件加分隔标题合并，正文未改写；两条残缺样本已有记录也在包内。本次没有补跑，也没有更改原CSV。完整逐帧JSON和相机序列保留在评测服务器，不全部打入复核包。

## 结果图

图均直接放在本目录，PNG可直接用于汇报。M0—M4依次为原AeroVLA、扩散头best、联合step 0、联合step 1000、联合final。

### 1. 全部30组结果

包含六个场景/划分和五模型；红框与星号表示两组partial，图中保留实际分母。

![全部30组闭环评测结果](closed-loop-overview.png)

### 2. 全部任务的易例与难例

参考轨迹长度不超过250 m为easy，其余为hard。数据来自原CSV：SR按整数成功数合并；SPL按有效样本数加权，受原表两位小数影响为近似值。两条残缺记录仍按原口径排除。

![五模型易难对比](easy-hard-comparison.png)

### 3. 完整场景的指标对照

Carla_Town04：seen 106条、unseen-object 14条，以及合并120条；五模型均完整。SR、OSR、SPL为百分数，NE为米。

![Carla_Town04五模型指标](Carla_Town04-metrics.png)

### 4. 同任务五模型轨迹：两类案例

按划分与UUID排序，分别取M1首个成功与首个未成功任务。这里的“成功/失败案例”按M1归类，不表示五个模型结局相同。保留原世界坐标；高度横轴为记录序号，不是同步时间。两例的坐标表均在复核包中。

成功案例：`078fea3b-5737-4d79-8a20-27c8996028ba`。

![M1成功任务的五模型轨迹](Carla_Town04-success-trajectory.png)

失败案例：`004de33f-a963-4f7e-acc7-c517c3d0b6b0`。

![M1失败任务的五模型轨迹](Carla_Town04-failure-trajectory.png)

### 5. 同任务五模型相机关键帧

对应上面的成功案例。每行一个模型，展示其前视/下视的首帧、中间帧和末帧，标注原记录序号；不同模型的列不代表时间同步。

![五模型前视与下视关键帧](Carla_Town04-keyframes.png)
