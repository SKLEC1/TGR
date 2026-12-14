# TGR 木薯粉虱检测与计数

TGR 在 YOLO26n 骨干网络中保留步长为 32 的深层特征，在 P2 和 P3 两个细网格上预测粉虱位置。合并同一叶片各图块的检测框后，精修头从原图提取局部像素，逐框校正边界。校正前后的置信度和虫数相同。

[英文说明](README.md) · [方法与对照](docs/METHOD.md) · [各配置结果](results/test_metrics.csv) · [图像划分](data_split.jsonl)

## 内容

- `configs/models/`：主网络、P5 删除对照、Full P2及 RT-DETR 配置。
- `configs/goal_architecture/`：主网络和两个相关结构的实际训练设置。
- `configs/formal_v1/` 包含七种外部基线和 Full P2 对照的训练配置。
- `scripts/reproduce.py` 提供数据准备、训练、预测、评价和测速命令。
- `scripts/goal_*` 实现预训练权重迁移、结构对照和推理时的尺度筛选。
- `src/data/`、`src/evaluation/`、`src/models/`：共享数据和各后端支持代码。
- `data_split.jsonl`：固定的原图级划分清单，3000条含1条排除记录。
- `checkpoints.json`：10个最终权重的目标相对路径、SHA256和验证阈值。
- `tests/`：小型合成数据与几何单元测试，不需要完整数据集。

仓库包含 [TGR 检测器权重](weights/trained/yolo26n_p2p3_context.pt)、[原分辨率精修头](checkpoints/native_box_refiner.pt) 和 [半分辨率对照](checkpoints/half_box_refiner.pt)。在本地保留这些相对路径即可复现 TGR。原始数据由数据集作者发布。

## 环境

主环境使用 Python 3.11，实验实际版本为 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、Ultralytics 8.4.138。单张 RTX4090；训练 AMP，最终比较推理 FP32，无 TF32。

```bash
python -m venv .venv
# 激活虚拟环境后，安装与本机驱动匹配的CUDA版本。
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

RT-DETR R18 需使用独立环境：torch 2.0.1+cu118、torchvision 0.15.2+cu118、numpy 1.26.4；见 `requirements-rtdetr.txt`。其预测在旧环境运行，保存的 COCO 预测可在主环境调用统一评价入口。YOLOv5 使用原生 v7.0 仓库及主环境，保留其兼容代码。

所有下列命令从本包根目录运行；路径由包位置、相对配置或命令行提供，不依赖原实验盘符。生成的运行记录会正常记录使用者自己的路径。

## 数据准备

下载 [Cassava Whitefly Dataset v3](https://data.mendeley.com/datasets/5g38399z9p/3)，解压后提供包含三个 abundance 子目录的根目录。数据许可为 CC BY 4.0，不随代码许可改变。

```bash
python scripts/reproduce.py prepare --raw-root /path/to/CassavaWhiteflyDataset
python scripts/reproduce.py view --config configs/goal_architecture/p2p3_context_s42_v1.json
```

`prepare` 只读原始图像/XML；按随包的固定划分生成 train/val 切片及原图 COCO 标注，不重划分，不生成测试训练切片。切片1280、重叠0.2、中心落入且可见比例至少0.5；生成目录已有内容会保留并报错。

`view` 给每个算法复制独立的 train/val 图像和标签，避免算法缓存污染其他输入。复制会占用额外存储；不会修改原始数据，也不会共享可写标签。更换算法时为其配置另建 view。原始数据位置仅在用户运行后记入被忽略的 `data/locations.json`。

原始训练2100图、验证450图、测试449图；训练切片16800张。源码中的 manifest/split 生成工具仅供了解划分过程；正式复现优先使用已有 `data_split.jsonl`。

## 主模型与结构对照训练

将官方 COCO 预训练 `yolo26n.pt` 放入 `weights/pretrained/`。主方法不是从木薯已训练父模型继续训练：同角色0–16层迁移，17–23层和新检测头按种子42初始化。

```bash
python scripts/reproduce.py train --config configs/goal_architecture/p2p3_context_s42_v1.json
python scripts/reproduce.py view --config configs/goal_architecture/p2p3_p5deleted_s42_v1.json
python scripts/reproduce.py train --config configs/goal_architecture/p2p3_p5deleted_s42_v1.json
```

最多150轮、batch16、每5轮原图验证；最佳权重为 `weights/best_original.pt`（相对于各配置的 run_directory），不是原生 tile mAP 所选的 best.pt。重启续训显式添加 `--resume`。未指定此参数时不覆盖已有 run。

复现七种外部基线或 Full P2 时，按 `configs/formal_v1/` 中的配置准备数据、预训练权重和相应的外部仓库，再使用同一训练入口。

## 最终预测与评价

各模型的权重路径、文件校验值及验证集选定的阈值见 `checkpoints.json`。下方命令对应精修前的双网格检测器。复现完整 TGR 时，添加 `--native-refinement`，见文末示例。使用自行训练的权重时，可通过 `--weights` 指定文件路径。

```bash
python scripts/reproduce.py predict --model-id yolo26n_p2p3_context --coco-gt data/processed/coco_gt_v1/instances_test.json --output runs/reproduction/compact_test
python scripts/reproduce.py evaluate --coco-gt data/processed/coco_gt_v1/instances_test.json --predictions runs/reproduction/compact_test/predictions.json --threshold 0.215 --output runs/reproduction/compact_test_metrics
```

正式评价需完整预测所有图像。`predict --limit 1` 只用于安装/迁移检查，不可作为论文结果。每张原图全部切片处理并还原坐标，内部边缘分数线性调整，NMS后执行最终坐标裁剪。

`evaluate` 不选择阈值，同时输出共同0.3点与提供的验证锁定点。阈值必须来自验证集；`checkpoints.json` 的值仅适用于已锁定的原权重。重新训练的模型应先在验证集通过 `src/evaluation/evaluate_coco_predictions.py --select-threshold` 选择F1点，再锁定测试设置。主检测AP使用maxDets=1000；计数不另截断为1000。

## 基线与消融权重

[版本 v1.0](https://github.com/SKLEC1/TGR/releases/tag/v1.0) 包含七种外部基线和三个结构对照的已训练检测器。TGR 与双网格对照共用检测器。运行以下命令可下载缺失的权重并按 SHA-256 校验已有文件。

```bash
python scripts/download_controls.py
python scripts/download_controls.py --check-only
```

如只需指定模型，可添加 `--models yolo26n yolo26n_p2`。`checkpoints.json` 的 `sha256` 对应发布文件，`original_sha256` 对应训练时选中的原始检查点。YOLO 检查点使用相对路径，Faster R-CNN 和 RT-DETR 提供实际评测所用的推理状态字典，省去优化器状态。所有用于推理的张量均与原始文件逐项核对。

## 推理结构消融与测速

```bash
python scripts/reproduce.py predict --model-id yolo26n_p2 --prune p2p3 --coco-gt data/processed/coco_gt_v1/instances_val.json --output runs/reproduction/pruned_p2p3_val
python scripts/measure_matched_latency.py --with-native-refinement --rtdetr-python <RT-DETR环境中的Python可执行文件> --coco-gt data/processed/coco_gt_v1/instances_val.json --output runs/reproduction/all11_latency
```

正文表 3 与图 4c 使用十一种配置的统一测速。上面的命令将原图精修插入检测框融合之后，图块采样、精修头推理和坐标修正均计入延迟。

`--prune p2` 用 Full P2 权重；`--prune p3` 用标准 YOLO26n 权重。只在内存裁剪，不保存为新的可训练图。P2/P3/P4 的三尺度对照使用 Full P2 权重与 `--prune p2p3p4`。它们继承父模型训练成本，不能把额外训练时间0写成总训练成本0。

加上原图精修配置后，共有 11 种配置。各配置均使用相同的 60 张验证照片，每个丰度组 20 张。每个模型在独立进程中运行，RT-DETR 使用单独的运行环境。三轮分别按原序、逆序和循环移位的顺序测试。每轮先预热 20 张，再逐图计时，范围从已解码图像至最终检测框。

## 外部仓库与许可

- YOLOv5：`https://github.com/ultralytics/yolov5`，提交 `915bbf294bb74c859f0b41f1c23bc395014ea679`，放入 `third_party/yolov5/`。
- RT-DETR：`https://github.com/lyuwenyu/RT-DETR`，提交 `46bd4f1821320f903baa17a69308cb1998fba570`，放入 `third_party/rtdetr/`。

第三方许可见 `licenses/`。木薯粉虱数据集由原作者按 CC BY 4.0 许可发布。

## 结果与校验

`results/` 中的 CSV 和 JSON 文件涵盖检测、计数、耗时、结构消融和高虫量组的逐张匹配结果。数据字段与论文图表的对应关系见 [结果说明](results/README.md)。

`release-manifest.json` 记录发布文件的 SHA-256。权重中与原实验计算机相关的路径已改为相对路径，所有张量内容保持一致。

## 原图局部边界框精修

在已有的 P2/P3 原图预测命令后加上 `--native-refinement`，即可在全局 NMS 后逐框读取原图。精修头只更新边界坐标，分数及输出顺序保持不变。精修头的实现见 `scripts/local_box_refiner.py`，已训练的 11,712 参数权重见 `checkpoints/native_box_refiner.pt`，配合 `yolo26n_p2p3_context` 的检测器检查点使用。输出摘要记录两份权重的哈希。正文 §3.4 和补充材料 §S13 给出局部采样、训练方式和分辨率对照。

```bash
python scripts/reproduce.py predict --model-id yolo26n_p2p3_context --native-refinement --coco-gt data/processed/coco_gt_v1/instances_test.json --output runs/reproduction/p2p3_native_test
```

配对分辨率精修头的训练命令见英文 README 的 Local refinement 一节。预测时使用 `--half-refinement` 可复现半分辨率对照。
