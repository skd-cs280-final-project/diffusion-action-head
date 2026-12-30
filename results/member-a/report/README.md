# CS280 成员 A｜无人机视觉语言导航评测与纽约案例

**总体成功率最高的是 M2，未见地图上表现最好的是 M0。** 对照五个模型时，需要区分已见场景、未见物体和未见地图。在未见物体上，M3 相较 M0 的成功率多 6.36 个百分点。在未见地图上，M3 比 M0 低 7.62 个百分点。

## V01 · 全组闭环结果

![V01，五模型在总体及三种划分下的四项指标](analysis/figures/V01.png)

[矢量 PDF](analysis/figures/V01.pdf) · [作图表](analysis/figures/V01-source-partial.csv) · [110 包来源索引](analysis/figures/V01-runs.csv) · [V03 难度复核](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-c/analysis/figures/V03-ABC/README.md)

| 模型 | 成功 / 有效 | SR ↑ | OSR ↑ | SPL ≈ ↑ | NE ≈ ↓ |
|---|---:|---:|---:|---:|---:|
| M0 原始 AeroVLA | 1,270 / 3,005 | 42.26% | 53.34% | 32.91% | 74.32 m |
| M1 扩散头 best | 1,254 / 3,005 | 41.73% | 54.44% | 33.17% | 71.91 m |
| M2 联合初始化 | 1,329 / 3,004 | 44.24% | 55.59% | 35.00% | 69.60 m |
| M3 联合 1,000 步 | 1,288 / 3,005 | 42.86% | 54.78% | 33.68% | 71.15 m |
| M4 联合 final | 1,249 / 3,004 | 41.58% | 54.76% | 33.09% | 73.12 m |

**图注**  固定单次策略，闭环 batch 1、最多 200 步、初始 seed 100。M1 至 M4 采用 DDPM，训练噪声日程 100，推理去噪 10 步。每个模型评测同一份 3,005 条任务清单。总体是下方三种划分的合计。SR 为成功占比，OSR 包括成功以及只达到 Oracle 条件的任务。SPL 衡量成功与路径效率，NE 是预测末点到参考轨迹末点的三维距离。单次评测无法给出跨训练种子的置信结论。

A、B、C 分别计入 5,010、5,008、5,005 次，共 **15,023 / 15,025**。M2 在已见 TropicalIsland 缺 1 条难例，M4 在未见地图 ModularPark 缺 1 条易例。仅从对应分母排除，任务正常结束但导航失败的记录保留。SR 与 OSR 由整数计数合并，B 的计数由分组百分比和实际分母反推。A 和 C 用逐任务 SPL、NE，B 用已舍入的分包均值按实际样本数加权，所以两项总体及分组结果为近似值。三人各自的 ModularPark 分片合为 958 条计划任务。

M2 总体成功率为 44.24%，比 M0 高 1.98 个百分点，SPL 约为 35.00%。M1 总体 SR 比 M0 低 0.53 个百分点，同时 NE 从约 74.32 m 降至约 71.91 m。平均末点误差变小和达到任务成功条件是两种不同结果。未见地图上 M0 的 SR 为 38.10%，其余四个模型均未超过 35%。这些是当前划分下的描述性比较。

## A 的闭环评测

![A 的六个场景划分，五模型的 SR 和 SPL](analysis/figures/A-scenes.png)

[场景表](analysis/figures/A-scenes.csv) · [逐任务成绩](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-a/episodes.csv) · [评测尝试](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-a/attempts.csv) · [指标日志](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-a/metrics-index.csv) · [运行命令](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/docs/team/member_a_commands.md)

| 模型 | 成功 / 有效 | SR ↑ | OSR ↑ | SPL ↑ | NE ↓ |
|---|---:|---:|---:|---:|---:|
| M0 原始 AeroVLA | 462 / 1,002 | 46.11% | 54.99% | 36.91% | 67.81 m |
| M1 扩散头 best | 455 / 1,002 | 45.41% | 55.39% | 37.03% | 66.92 m |
| M2 联合初始化 | 475 / 1,002 | 47.41% | 55.99% | 38.55% | 67.46 m |
| M3 联合 1,000 步 | 474 / 1,002 | 47.31% | 56.19% | 38.37% | 64.47 m |
| M4 联合 final | 444 / 1,002 | 44.31% | 53.79% | 36.49% | 69.79 m |

A 的 30 个运行包覆盖五模型各 1,002 条，含易例 520、难例 482。模型间共同任务集完整，无重复、无缺失。按逐任务结果，M2 和 M3 仅相差 1 次成功。M3 的 OSR 最高、NE 最低。NYCEnvironmentMegapa 已见划分中，M4 成功率为 58.01%，而在已见 Town07 仅为 18.33%。M0 在 ModularPark 成功 141/337 次，领先 A 分片中的其他模型。Town07 未见物体只有 11 条，不能仅据此推断场景难度。

**运行及局限**  A 的闭环结果由成员 C 协助执行，使用单张 RTX 4090 和仓库版本 [d73b2d3](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/d73b2d3bd15b93b175bd43977dcc43a49ebe9d54)。此处按 A 的冻结清单核验归属、日志和统计。记录显示 4,882 次起点告警，其中 777 次带首帧碰撞标记，未确定这些告警对结果的影响方向。第 20、22、27 包中断后续跑，未恢复随机数状态。C 自身原预检的限制见[事后核查](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-c/evidence/postcheck/README.md)。实际协作分工应在提交中保留，并与[个人任务单](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/docs/team/member_a.md)的独立执行要求核对。

## V04 · 同口径全量验证（17 / 25）

![V04 阶段图，B 的八个点保留为空](analysis/figures/V04-partial.png)

[A 的完整离线报告](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/docs/team/member-a/offline-eight-checkpoints/report.md) · [C 的原表](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/84b599378e592bacb7ef8f0fefbef9f89679e4d4/results/member-c/offline/offline.csv) · [25 点作图表](analysis/figures/V04-partial.csv)

在 seed 42 的固定验证集上评估 761 条轨迹、41,176 帧，离线 batch 2，去噪 10 步。A 的 8 个和 C 的 9 个检查点均有记录。A 的 8 个点中，step 1,000 的归一化动作 MSE 最低（0.01876），step 7,000 的 LAND F1 最高（93.01%）。合并现有 17 个点后，初始化的动作 MSE 为 0.01803，终点为 0.01949。归一化动作 MSE 只含前向、垂向、偏航。LAND 是独立的降落判断。图中相邻可用点以线段相连，缺失处断开，不插值。

### 历史验证补充材料

![B 的训练监控子集与独立历史参考](analysis/figures/V04-B-monitor.png)

[B 的 9 行历史记录](analysis/figures/B-history.csv) · [补充图 PDF](analysis/figures/V04-B-monitor.pdf) · [全量图 PDF](analysis/figures/V04-partial.pdf)

B 提供的 9 行来自检查点保存的 training_metadata.last_validation。复核了样本数、混淆矩阵、Precision、Recall 和 F1，8 个联合检查点的子集哈希均一致。原训练配置使用两种验证范围。下表区分各自用途。

| 来源 | 帧数 / 轨迹数 | 用途 |
|---|---:|---|
| A、C 的 17 个联合检查点 | 41,176 / 761 | 全量 V04 主图 |
| B 的 8 个联合检查点 | 512 / 355 | 单独展示同一监控子集的历史趋势 |
| B 的 diffusion_head_best | 41,176 / 761 | 历史全量参考，独立列出 |

固定 512 帧子集仅含 13 个 LAND 正例。第 8,000 和 14,000 步各漏检 1 个，F1 为 92.31%。其余六个检查点均检出 13 个正例，F1 为 96.30%。全部八个点都误报 1 次。不能把子集上的高 F1 解释为相对全量验证的提升。head best 的历史全量统计为 TP 830、TN 40,214、FP 52、FN 80，F1 为 92.63%。

若要形成 25 个可直接比较的联合检查点，还需在同一完整验证集上评测 2,000、5,000、8,000、11,000、14,000、17,000、20,000、23,000 步。head best 不占联合训练横轴上的点位。若课程验收要求重新推理，其历史记录也需另行标记。

## V06 与 V07 · 纽约已见场景

[六个划分的 12 个候选案例](analysis/figures/A-case-index.csv) · [选例和运行来源](analysis/figures/V06-selected.csv) · [轨迹数值](analysis/figures/V06-details.csv) · [双视角帧索引](analysis/figures/V07-frames.csv)

对每个划分的五模型共同任务集按 UUID 字典序排列，以 M1 的首个成功和首个未成功任务为候选。以下两条来自 A 任务数最多的已见场景 NYCEnvironmentMegapa。两条均核对正式结果目录、任务清单、参考坐标、采纳尝试和末点三维误差。M1 两条均来自第 22 包续跑后的第二次尝试，其余模型来自第一次尝试。十条记录中有八条起点告警，三条带首帧碰撞标记，最大起点偏差为 0.157 m。

图中保留世界坐标，X、Y 使用同一比例，同一案例的五组坐标范围一致。参考终点只代表参考轨迹的末点。每条轨迹先按原记录编号配对前视、下视和状态。在首帧、倒数第二帧和末帧之外，再从剩余可用帧中取一个距参考 XY 采样点最近距离最大的帧。此帧用来定位相对路径偏离，不能直接推断错误原因。不同模型的记录编号不代表同步时间。

### 案例一 · 五个模型均成功，路径效率有差异

**049d8411-b320-48fd-ba8b-48391985bad2**  ·  易例  ·  参考轨迹 163.60 m

![五模型易例轨迹](analysis/figures/V06-success.png)

五个模型的末点误差都在 2.57–3.26 m 之间。M1 的 SPL 最高，为 93.36%，M2 为 79.22%。即便都完成任务，路径效率也有约 14 个百分点的差距。M3 的末点最近，SPL 为 92.95%，与 M1 很接近。

![五模型易例关键帧](analysis/figures/V07-success-preview.png)

[高清 PNG](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/member-a-results-v1/V07-success.png) · [矢量 PDF](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/member-a-results-v1/V07-success.pdf)

五个模型的末帧下视图中都能看到浅色车辆。M1 的第 90 帧与 M4 的第 150 帧对应各自选出的中间偏离帧，适合结合上图查看转弯位置。

### 案例二 · 长路线出现不同的终止位置

**0386165f-ef66-44ba-aeab-8d0d220b5422**  ·  难例  ·  参考轨迹 491.12 m

![五模型难例轨迹](analysis/figures/V06-failure.png)

M0、M2、M4 均成功，末点误差小于 3 m。M1 的记录止于第 570 帧，末点误差 172.56 m。M3 仅保存至第 45 帧，末点误差 348.65 m。该模型在短轨迹内的 XY 偏离较小，却未走完整条路线。因此需要结合终止位置、记录长度和结局理解偏离数据。

![五模型难例关键帧](analysis/figures/V07-failure-preview.png)

[高清 PNG](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/member-a-results-v1/V07-failure.png) · [矢量 PDF](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/member-a-results-v1/V07-failure.pdf)

成功的三个模型在末帧下视中都能看到红色车辆。M1 的末帧仍可见楼顶，M3 的末帧显示高处的路口和建筑。M1、M3 的日志均记为 legacy_collision_or_blockage。该标记可能包含碰撞、受阻或其他触发条件，无法单独证明物理碰撞。

## A 的独立预检记录

[15 条预检明细](analysis/figures/A-preflight.csv) · [五模型预检统计](analysis/figures/A-preflight-metrics.csv) · [输入核验摘要](analysis/input-checks.json)

3 个 UUID × 5 个模型均保存了可读记录，包含 3,810 条状态及 774 对双视角图像。15 条均触发起点诊断，7 条带首帧碰撞标志，6 条起点偏差至少 1 m。最大值 10.154 m，来自 M0 的 c3f9fc36-7c55-4a48-8213-5adce9b35b12。预检文件记录了起点漂移并允许继续正式评测。完整性核验只说明资料齐全，不能说明起点正常。预检结果单独保留，不进入 A 的 5,010 次正式统计。

## 来源和复现

原始仓库版本为 [84b5993](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/84b599378e592bacb7ef8f0fefbef9f89679e4d4)。本次增加 B 的 CSV、C 的两个原始 ZIP。对两份清单所列的 10,782 个文件逐一复核 SHA-256。正式案例含 3,805 条状态、769 对相机图像，图板共选 40 对。仓库内 V07 使用预览图，完整成果包中保留 300 dpi 图片和 PDF。全部 10 条正式轨迹和 15 条预检的末点误差均由保存坐标复算。原始 ZIP 和运行机绝对路径未打入发布包。

- [图表登记](analysis/visualizations.json)记录来源及规则。[关键帧和坐标](A-NYC-selected.zip)包括复现 V06 与 V07 的必要数据。可在本包根目录执行 `python render_cases.py A-NYC-selected.zip`。需要 NumPy、Matplotlib 和 Pillow。默认字体为微软雅黑，也可通过 CJK_REGULAR、CJK_BOLD 指定字体路径。
- `python figures.py` 重新绘制 V01、A 场景图、V04 全量阶段图。`python history.py` 绘制历史监控附图。`aggregate.py` 需在有完整输入 Git 对象的固定仓库中运行。
- 如保留原始附件，`python check_sources.py 附件所在目录` 会重新核验并生成紧凑案例包。输入文件名保持原样。所有图表仅使用实际保存记录，未补跑模型。
