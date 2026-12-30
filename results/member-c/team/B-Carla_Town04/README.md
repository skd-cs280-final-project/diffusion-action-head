# 成员 C 对成员 B 闭环结果的交叉复核

2026 年 12 月 27 日（北京时间）由 Codex 协助成员 C 进行文件复核。依据[评测手册第 10 节](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/docs/guides/inference_test_handbook.md)，选取成员 B 已提供五模型日志和对应图的完整场景 Carla_Town04。此前 TropicalIsland 仅完成表格核算。本记录不代替成员本人签字。

**Carla_Town04 的两个划分共 600 条结果，清单、五模型身份、终止记录、指标和图表相符。** B 的另外两条记录因保存不完整仍列为缺失。按各模型实际有效数汇总，全组为 **15,023 / 15,025**。

## 两条缺失如何计入统计

[原始存档](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-b/B-crosscheck-Carla_Town04.zip)中的 `incomplete-records.log` 提供两次运行的覆盖记录和可读取的状态。两条 UUID 都在各自的输入清单中，均缺 `ori_info.json`。难度由原计划与实际分组人数的差额确定。

| 模型及划分 | UUID | 记录核查 | 有效 / 计划 |
|---|---|---|---:|
| M2 已见 TropicalIsland，难例 | `73c5a5b5-8fe3-4acd-84ad-d899745b455d` | 371 条可读位置记录，目录有成功前缀，完整性校验未通过 | 164 / 165 |
| M4 未见地图 ModularPark，易例 | `2701af05-88b3-4fba-9886-a8787ca91c69` | 704 条可读位置记录，另有空文件 `000704.json` | 309 / 310 |

B 反馈复跑未成功。公开包未提供本次复跑的独立记录，现有证据只能确认保存不完整，无法判定输入样本本身有故障。两条记录保留在缺失清单中，从对应模型的有效分母排除，既不补零也不按目录前缀计成功。其余模型的有效结果和所有完整的导航失败正常计入。若做严格的同任务配对比较，需另按该比较所涉模型的共同 UUID 取交集。

| 全组模型 | 计划 | 有效 | easy | hard |
|---|---:|---:|---:|---:|
| M0、M1、M3 各自 | 3,005 | 3,005 | 1,553 | 1,452 |
| M2 | 3,005 | 3,004 | 1,553 | 1,451 |
| M4 | 3,005 | 3,004 | 1,552 | 1,452 |

[分母核对表](denominators.csv)按 [A 的 30 包完整提交](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/b41d4af81900819412efe64fcb4d6c96bbf9869f/results/member-a/closed-loop-results.csv)、[B 的 30 包](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-b/closed-loop-results.csv)和 [C 的 50 包](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-c/closed-loop-results.csv)汇总。A 的 5,010 条已包含之前的 25 包。B 有效 5,008 条，C 有效 5,005 条。[缺失明细](incomplete.csv)逐条记录证据。

## 完整场景的复核方法与结果

- **输入与身份**　核对 [B 任务单](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/configs/course/assignments/b.json)与输入文件 SHA-256。按路径中的 UUID 对帧级清单去重，已见 106 个，未见物体 14 个。对照 12 段推理日志中的清单路径、模型加载目录、结果目录和 12 段模拟器日志中的场景与端口。每模型两个划分各与清单完全对应，未发现重复、遗漏或额外 UUID。见[运行与摘要](runs.csv)。
- **中断与续跑**　M4 已见划分三次加载量依次为 106、60、31，保存的唯一结果依次为 46、29、31。首段有 RPC 超时，第二段在任务执行中结束，第三段补齐。进度条未用作完成数。部分日志含清理临时目录时的错误，已按实际保存路径和最终指标核对覆盖。
- **按任务计数**　从每次保存前的终止信息和结果路径前缀交叉确认结局。[600 条记录](outcomes.csv)中有 191 次成功、70 次仅 Oracle、339 次其余失败。按模型和划分分别用成功数计算 SR、成功数加仅 Oracle 数计算 OSR，与 B 表中两位小数相符。
- **指标与图**　10 份指标日志的 full、easy、hard 共 [30 组](metrics.csv)，各组样本数及 SR、OSR、SPL、NE 均与总表相符。用包内 `scene-metrics.csv` 两个划分的未舍入均值按 106 和 14 加权，得到合并值，与场景图中 60 个标值逐项对照。另核对 B 的 30 组 SR 和 SPL 总览，以及易难图各组的有效数和成绩。易难图的 SPL 按各组已舍入均值加权，属于近似值。
- **轨迹与关键帧**　按划分、UUID 排序，M1 首个成功例为 `078fea3b-5737-4d79-8a20-27c8996028ba`，仅 M1 成功。M1 首个失败例为 `004de33f-a963-4f7e-acc7-c517c3d0b6b0`，M2、M3、M4 成功。用两份轨迹 CSV 按三维坐标计算参考终点距离和路径长度，按[仓库算法](https://github.com/skd-cs280-final-project/diffusion-action-head/blob/1baaaa55127588ce873a7fd9aac18208a3021654/utils/metric.py)在参考长度中扣除 20 米，10 条对应轨迹的 NE、SPL 均与图注相符。[案例核算表](cases.csv)保留成功例五组前视、下视关键帧的标注序号，均落在相应轨迹范围内。不同模型的帧号不表示同步时间。

## 复核边界

[成员 B 发布目录与六张展示图](https://github.com/skd-cs280-final-project/diffusion-action-head/tree/1baaaa55127588ce873a7fd9aac18208a3021654/results/member-b)固定于提交 `1baaaa5`。复核包 SHA-256 为 `be66d32d50c3b21395771564943b21f8b8401e73810c98f05e254a61db2110dd`。本次只读复核，未重跑推理或改变 B 的成绩。

完整场景的 600 条逐帧 JSON 和原始双视角序列仍在 B 的运行机上。此处可核对公开资料的内部一致性，未独立重算所有轨迹的 SPL、NE，未逐像素比对相机源文件，也无法仅凭模型目录确认各权重的字节内容。若课程要求人工签字或源文件级验收，仍需成员本人确认上述材料。
