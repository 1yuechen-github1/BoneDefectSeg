# Bone-Seg

## 预训练、微调、测试

新增 finetune.py：只加载预训练模型参数，重新创建优化器、学习率计划和最佳分数，
从微调第 0 轮开始，全网络更新。默认学习率 2e-5、batch_size=2，损失和采样沿用 train.py。
与断点续训不同，预训练的 epoch、优化器和调度器不会带入新微调任务。

```bash
python train.py --dataset_dir ./synthetic --results_dir ./results --task pretrain --model unet3d --channel_mode 3 --num_epochs 100 --batch_size 2
python finetune.py --pretrained ./results/pretrain/weight/best.pt --dataset_dir ./real --results_dir ./results --task finetune --model unet3d --channel_mode 3 --num_epochs 50 --lr 2e-5
python test.py --dataset_dir ./real --results_dir ./results --task finetune --model unet3d --channel_mode 3
```

以上示例使用已预处理数据。真实数据需包含 imagesTr/labelsTr、imagesVal/labelsVal，
测试读取 imagesTs/labelsTs；各集合按患者独立划分。也支持 --preprocessed_dir 指定通道目录。
模型、通道模式及预处理定义须与预训练一致；这份微调入口沿用现有网络，不增加牙齿门控结构。
微调输出 best.pt/last.pt 可直接用于现有 test.py；使用不同 task 保留预训练权重。
微调中断后，将 finetune 命令的 --pretrained 路径替换为 --resume，恢复微调状态。
num_epochs 是微调阶段总轮数。若要保存 best.pt，至少应执行一次验证（默认每 2 轮）。

## 通道模式

一份五通道数据即可用于全部实验：先以 `preprocess.py --channel_mode 3` 导出一次，
训练和测试通过 channel_mode 选择输入，忽略未选通道：

| 训练/测试模式 | 读取文件后缀 | 输入通道数 |
|---|---|---|
| 1 | _0000、_0001、_0002、_0003 | 4 |
| 2 | _0000、_0004 | 2 |
| 3 | _0000、_0001、_0002、_0003、_0004 | 5 |

模式 2 单独预处理也输出 _0000 和 _0004；旧模式 2 的 _0001 牙齿文件需重新导出。
各实验使用不同 task 保存权重，测试时使用与对应训练一致的模式。

`preprocess.py`、`train.py` 和 `test.py` 使用相同的 `--channel_mode {1,2,3}`，默认 1：

| 模式 | 通道顺序 | 数量 |
|---|---|---|
| 1 | CT、低灰度概率、局部标准差、骨表面距离 | 4 |
| 2 | CT、二值牙齿 Mask（牙齿为 1，其余为 0） | 2 |
| 3 | 模式 1 的四通道 + 模式 2 的二值牙齿 Mask（CT 不重复） | 5 |

模式 2、3 的牙齿通道均为二值 Mask：牙齿为 1，其他位置为 0，不计算牙齿距离。
tooth_sigma_mm 仅保留命令行兼容性，不影响输出。模式 2、3 需提前预处理。
牙齿 Mask 直接按 `Tooth/Defect_000.nii.gz` 配对，Tooth 下不分训练、验证、测试子目录，
必须与 CT 空间信息一致。默认读取 dataset_dir/Tooth，也可用 --teeth_mask_dir 指定其他位置。
CT 读取 imagesTr/imagesTs，缺损标签读取 labelsTr/labelsTs；如有验证集则读取 imagesVal/labelsVal。
预处理只导出影像通道，训练仍从 dataset_dir 读取对应缺损标签。
默认所有正值均为牙齿；多类别标注需用 `--tooth_labels 3 4` 等参数指定真实牙齿类别。

```powershell
python preprocess.py --dataset_dir ./dataset --output_dir ./priors_mode2 --channel_mode 2 --teeth_mask_dir ./teeth_masks --tooth_sigma_mm 10 --intensity_min -1000 --intensity_max 4000
python train.py --dataset_dir ./dataset --preprocessed_dir ./priors_mode2 --channel_mode 2 --model unet3d --task teeth_distance --batch_size 2
python test.py --dataset_dir ./dataset --preprocessed_dir ./priors_mode2 --channel_mode 2 --model unet3d --task teeth_distance
```

切换模式时使用独立输出目录和训练任务；不同通道数的权重不能直接互载。

断点续训：在原训练命令末尾添加 `--resume`，自动读取当前
`results_dir/task/weight/last.pt`；也可使用 `--resume /path/to/last.pt`。
每完成一轮保存 last.pt，恢复模型、优化器、学习率调度器、AMP scaler、轮数和最佳 Dice。
中途打断的一轮会从头重跑；随机采样序列不保证与未中断运行完全一致。
`--num_epochs` 是包含已完成轮数的总目标，例如已完成 40 轮，设为 100 会继续到第 100 轮。
保持模型、数据、batch_size 和原总轮数一致可延续原学习率计划；改变总轮数会调整后续余弦计划。
仅包含模型权重的旧文件会从第 0 轮开始，无法恢复训练进度。

独立的三维骨缺损二分类分割项目，基于 ImplantNet-main 的训练引擎和模型。
本目录不依赖原项目；原项目文件不做修改。

## 数据

输入单通道 NIfTI CT，预处理后组成四通道；标签 0 为背景，所有大于 0 的值视为骨缺损。
请提供“缺损区域”标签；若使用完整骨骼标签，模型学到的是骨骼分割。
影像和标签的尺寸、原点、间距、方向必须匹配。

```text
dataset/
  imagesTr/case001_0000.nii.gz
  labelsTr/case001.nii.gz
  imagesVal/case002_0000.nii.gz
  labelsVal/case002.nii.gz
  imagesTs/case003_0000.nii.gz
  labelsTs/case003.nii.gz
```

影像名也支持 case001.nii.gz。训练、验证、测试必须按患者独立划分，
避免同一患者的 ROI 分散到不同集合。直接按目录配对，不需要额外的数据集描述文件。

## 安装和运行

在本目录的 Python 环境中安装依赖；PyTorch 请根据显卡安装匹配的 CUDA 版本：

```powershell
pip install -r requirements.txt
python train.py --model unet3d --task BoneDefect_UNet3D --dataset_dir ./dataset --num_epochs 400 --batch_size 2
python test.py --model unet3d --task BoneDefect_UNet3D --dataset_dir ./dataset
```

支持 unet、segresnet、unetr、vnet、unet3d、resunet3d。
使用 Python 命令运行，显存不足时降低 batch_size。所有模型默认接收四通道输入。

## 四通道预处理

训练、验证、测试共用同一预处理，在整幅 CT 上计算后同步裁剪、翻转：

1. C1：按 intensity_min/intensity_max 截断并归一化的 CT。
2. C2：原始灰度的低灰度概率 `exp(-0.5 * ((I - low_mean) / low_sigma) ** 2)`。
3. C3：归一化 CT 的局部标准差，默认 5×5×5 窗口，边界反射填充。
4. C4：以原始灰度阈值提取骨，计算到骨表面体素的三维欧氏距离；使用真实体素间距，截断至 distance_max_mm 后归一化。未找到骨时为全 1。

全部先验只从 CT 计算，不使用缺损标签。默认 low_mean=0、low_sigma=50、
bone_threshold=300、distance_max_mm=20，灰度参数均为原始 CT 单位。
这些是起始参数，需按 HU 或 0～255 等实际数据范围调整；例如 0～255 数据必须设置合适的骨阈值。
训练、测试须使用一致的预处理参数；旧单通道权重需要重新训练。

默认在线计算。也可提前导出四个通道，再由训练和测试读取，减少每轮计算：

```powershell
python preprocess.py --dataset_dir ./dataset --output_dir ./priors --intensity_min -1000 --intensity_max 2000 --low_mean 0 --low_sigma 50 --bone_threshold 300
python train.py --model unet3d --task BoneDefect_UNet3D --dataset_dir ./dataset --preprocessed_dir ./priors --batch_size 2
python test.py --model unet3d --task BoneDefect_UNet3D --dataset_dir ./dataset --preprocessed_dir ./priors
```

导出目录保持 imagesTr/imagesVal/imagesTs 结构，每例输出 `_0000`～`_0003.nii.gz`，
分别对应 C1～C4，保留原始空间信息。原始 CT 和标签仍从 dataset_dir 读取。
preprocessed_dir 中的通道直接使用，不再归一化；修改预处理参数或原始 CT 后应重新导出。
导出目录请与原始数据目录分开。不生成额外的 JSON 文件。

也支持将已预处理的四通道和标签放在同一个数据集根目录，直接用 `--dataset_dir`：

```text
prepared_dataset/
  imagesTr/Defect_000_0000.nii.gz
  imagesTr/Defect_000_0001.nii.gz
  imagesTr/Defect_000_0002.nii.gz
  imagesTr/Defect_000_0003.nii.gz
  labelsTr/Defect_000.nii.gz
  imagesVal/...
  labelsVal/...
```

此时自动识别并堆叠 `_0000`～`_0003`，每例只读取一个标签，不需要传 `--preprocessed_dir`。
四通道必须是 preprocess.py 导出的格式，C1 已归一化，不会再应用 intensity_min/intensity_max。
只有单通道 CT 时在线生成先验；发现部分先验但通道不全时直接报缺失文件，避免混用。
`--preprocessed_dir` 仍可显式指定单独保存的四通道目录；该参数由 preprocess.py 的
`add_preprocess_args()` 注册，并在 train.py 和 test.py 的参数解析中调用。

默认假设影像灰度范围为 0～255，按该范围截断并归一化。
若使用原始 CT HU，必须按实际数据调整，例如
--intensity_min -1000 --intensity_max 2000；训练与测试使用相同参数。
这只是示例范围，需根据扫描和任务选择。

训练使用 128³ 随机采样块，验证使用 128³ 中心区域。
测试采用 128³ 滑窗、50% 重叠和 Gaussian 融合覆盖整幅图像，
因此测试 Dice 是全图 Dice，与训练时的中心区域验证 Dice 范围不同。
输出位于 results/<task>/predict，保持原始尺寸、原点、体素间距和方向。
默认权重为 results/<task>/weight/best.pt，也可用 --checkpoint 指定；
训练用 --resume 恢复 last.pt。骨缺损任务建议重新训练。
