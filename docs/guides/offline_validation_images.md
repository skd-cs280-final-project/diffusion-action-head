# 离线评估用的验证集图像

成员 C 的 [9 个 checkpoint](../team/member_c.md#离线模型) 共用成员 A 评估 8 个 checkpoint 时的完整验证集。**下载一次即可跑全部 9 个模型。** 闭环任务按成员分场景，离线评估统一使用 11 个场景的全部 761 条验证轨迹。每帧都有前视和下视两张图，共 41,176 帧、82,352 张 PNG。

## 已有标注和划分时

更新到包含本指南的版本，在仓库根目录执行以下命令。需要 Python 3.9 或更高版本和 `curl`，无需 GPU。建议留出 20 GiB 空间，用于 8.43 GiB 的 ZIP 缓存及解压后的图片。

```bash
python scripts/download_validation_images.py
```

脚本从 [GitHub Release 下载验证集](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/tag/offline-val-seed42-v1)，按[清单](../../configs/course/validation-images.json)逐包核对大小和 SHA-256，再写入 `dataset_raw/`。不需要重新下载模型或仿真环境。原来的 `inference-assets-v1` 即使指定 `--scope all` 也不含这些 PNG。

脚本只读取以下两个文件，保留原始划分和帧号。

- `data/continuous_split_seed42.json` 中的 `val` 确定场景及轨迹 UUID。
- `data/aerovla_train_dataset.json` 中的 `traj_rel_dir` 和 `img_name` 确定每帧对应的两个文件。若缺标注，见[资源下载说明](resource_download.md#按个人分工下载)。

以下是一对实际路径。运行评估时，`--data-root` 指向场景的上一级目录。

```text
dataset_raw/Carla_Town01/0211693e-1bed-4a8c-a245-f04d8de35452/frontcamera/000000.png
dataset_raw/Carla_Town01/0211693e-1bed-4a8c-a245-f04d8de35452/downcamera/000000.png
```

## 验收并开始评估

已有图片或从其他机器复制图片后，可以离线检查每一个预期路径和 PNG 文件头。该检查不会联网，也不会重新下载或解压文件。

```bash
python scripts/download_validation_images.py --verify-only
```

成功时最后一行应为

```text
OK: 761 trajectories, 41,176 frames, 82,352 PNGs (frontcamera + downcamera)
```

然后使用[成员 C 的全量离线命令](../team/member_c_commands.md#全量离线命令)，依次运行 `joint_init`、从 3,000 到 21,000 每隔 3,000 步的 7 个 checkpoint 和 `joint_final`。保持 `--seed 42`、`--batch-size 2` 和相同的划分文件，便于比较结果。

## 断网、已有文件和自定义目录

- 下载中断后重跑原命令即可。已通过校验的 ZIP 会复用，未完成的单个 ZIP 会重新下载。脚本保留内容相同的图片，遇到不同内容会停止并显示路径。先移走冲突文件或指定新目录，再重试。
- 如缓存校验失败，仅移走报错的 ZIP 后重跑。若只想检查文件是否缺失，使用 `--verify-only`。若要核对图片内容，运行正常安装命令，脚本会逐字节比对已有图片与通过 SHA-256 校验的 ZIP。
- 若数据另存到其他磁盘，安装和检查都加上相同的 `--data-root`。评估命令也要同步改成该路径。可以用 `--data-json` 和 `--split-json` 指定已有标注及划分文件。

```bash
python scripts/download_validation_images.py --data-root /mnt/data/dataset_raw --cache /mnt/data/val-zips
python scripts/download_validation_images.py --data-root /mnt/data/dataset_raw --verify-only
```

## 在另一台机器下载

计算节点不能联网时，可以在能联网的机器上用 GitHub CLI 下载全部 95 个独立 ZIP 和 [SHA256SUMS](https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/offline-val-seed42-v1/SHA256SUMS)。在 Linux 下执行

```bash
gh release download offline-val-seed42-v1 --repo skd-cs280-final-project/diffusion-action-head \
  --pattern '*.zip' --pattern SHA256SUMS --dir eval_results/validation-images --skip-existing
(cd eval_results/validation-images && sha256sum -c SHA256SUMS)
```

把整个 `eval_results/validation-images/` 缓存目录复制到目标仓库的相同位置，再执行本页第一条命令。缓存齐全时脚本会直接使用本地文件。每个 ZIP 的第一层就是场景名，手动解压时应全部解压到同一个 `dataset_raw/`，不要按压缩包名创建额外目录。单个 ZIP 可能只包含某条轨迹的部分帧或一个视角。

## 数据来源

图像来自 [TravelUAV 数据集的固定版本](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV/tree/faa8f2514156455ea7423464cc1295e6f92575cb)，原项目见 [TravelUAV](https://github.com/buaa-colalab/TravelUAV)。本次按课程验证划分筛选并重新分包，保留原 PNG 内容、文件名及相对路径。使用时请遵守原数据集的使用和引用要求。
