# CSGO 图像风格迁移：基线微调与潜空间风格统计约束

生成式人工智能课程项目。输入内容图、风格参考图和内容描述，生成保留内容结构并匹配参考风格的图像。本项目基于官方 CSGO 预训练模型，提供适配器微调基线，以及加入潜空间风格统计约束的改进版，并提供数据准备、生成和评测流程。

本 README 使用当前仓库中已有的脚本名称。所有命令均在仓库根目录执行，采用 Bash；数据和权重按下文放置在本地。仓库的运行流程不依赖已有实验结果或汇报文档。

## 1. 主论文与原始代码

| 项目 | 信息 |
| --- | --- |
| 主论文 | **CSGO: Content-Style Composition in Text-to-Image Generation** |
| 作者 | Peng Xing、Haofan Wang、Yanpeng Sun、Qixun Wang、Xu Bai、Hao Ai、Renyuan Huang、Zechao Li |
| 年份／编号 | 2024，arXiv:2408.16766 |
| 论文链接 | [arXiv](https://arxiv.org/abs/2408.16766) |
| 官方项目页 | [csgo-gen.github.io](https://csgo-gen.github.io/) |
| 原始代码 | [instantX-research/CSGO](https://github.com/instantX-research/CSGO) |
| 本项目基于的上游提交 | `fefec09cf680d9796b92a64282ceb12501b9f977`，短哈希 `fefec09` |
| 提交时间／说明 | 2024-09-05，`fix bug` |
| 初始化权重 | [InstantX/CSGO](https://huggingface.co/InstantX/CSGO) 的 `csgo_4_32.bin` |

上述提交标识上游代码基准，不代表本组新增代码已经包含在该提交中。官方仓库提供模型与推理实现；本组补充当前 `training/` 中的数据准备、训练和评测流程，以及对应配置。

评测还使用 [CSD](https://github.com/learn2phoenix/CSD)、[OpenAI CLIP](https://github.com/openai/CLIP) 和 [DINOv2](https://huggingface.co/facebook/dinov2-large)。当前 `third_party/CSD`、`third_party/CLIP` 为本地源码副本，未单独记录上游提交；外部模型权重也未完整锁定下载 revision，因此这里不声称已实现逐字节复现。原项目、第三方代码、数据与权重的来源说明和许可证应分别保留。

## 2. 本组实现与改进方法

### 2.1 模型及训练范围

基础模型采用 SDXL Base 1.0、修正的 SDXL VAE、Tile ControlNet，以及 IP-Adapter 配套的 CLIP 图像编码器。内容和风格分别经过独立 Resampler，得到 **4 个内容 token、32 个风格 token**。

正式比较包括：

| 版本 | 初始化 | 本地训练目标 | 训练范围 |
| --- | --- | --- | --- |
| 官方模型 | 官方 `csgo_4_32.bin` | 本地不继续训练 | 直接推理 |
| 微调基线 | 同一官方权重 | 扩散去噪 MSE | 全部适配器 |
| 改进版 | 同一官方权重 | 去噪 MSE + 潜空间风格统计损失 | 全部适配器 |

“全部适配器”指内容／风格投影模块，以及 U-Net、ControlNet 中的注意力适配器。VAE、文本编码器、图像编码器和 SDXL 原有主干参数冻结。配置为可训练的参数约为 6.23 亿，并非对整个 SDXL 进行全参数微调。

另提供 `trainable_scope: projections`，只训练内容／风格投影模块，约 3.34 亿参数，用于训练范围对比。参数规模按 `requires_grad` 统计。

### 2.2 基线损失

用冻结 VAE 将配对目标图 $T$ 编码成潜变量 $z_0$，随机采样时间步 $t$ 和高斯噪声 $\epsilon$：

$$
z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon.
$$

以内容图 $C$、风格图 $S$ 和描述 $P$ 为条件预测噪声，最小化：

$$
\mathcal L_{\mathrm{noise}}
=\mathbb E\left[\operatorname{MSE}
\left(\epsilon_\theta(z_t,t,C,S,P),\epsilon\right)\right].
$$

当前配置为 `prediction_type: epsilon`。官方论文也采用条件扩散去噪目标；本组基线是在另一数据集上的继续微调，不等同于完整复现官方训练规模。

### 2.3 改进版损失

从预测噪声恢复干净潜变量估计：

$$
\hat z_0=\frac{z_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta}{\sqrt{\bar\alpha_t}}.
$$

将风格图编码为潜变量 $z_s$，在每个通道的空间维度计算均值与标准差，并比较其绝对差：

$$
D_{\mathrm{style}}
=\frac1K\sum_{k=1}^{K}\left(
|\mu_k(\hat z_0)-\mu_k(z_s)|+
|\sigma_k(\hat z_0)-\sigma_k(z_s)|\right).
$$

风格潜变量取 VAE 分布的众数；目标潜变量从 VAE 分布采样，两者均使用 VAE 的缩放因子。使用 $\bar\alpha_t$ 降低高噪声时间步的不稳定估计的贡献：

$$
\mathcal L_{\mathrm{style}}=\mathbb E[\bar\alpha_tD_{\mathrm{style}}],
\qquad
\mathcal L_{\mathrm{improved}}
=\mathcal L_{\mathrm{noise}}+0.1\mathcal L_{\mathrm{style}}.
$$

该约束对齐潜空间逐通道统计，不要求复制风格图的空间布局。当前正式方法是风格统计约束；早期蒸馏配置不属于本 README 的主实验入口。CSD、CAS、LPIPS 仅用于评估，不参与反向传播。

## 3. 代码入口

```text
configs/
  baseline_a6000.yaml                       # 全部适配器基线模板
  improved_style_stat_all_adapters_a6000.yaml # 全部适配器改进版模板
  baseline_projection_a6000.yaml            # 仅投影模块基线
  improved_style_stat_a6000.yaml            # 仅投影模块改进版
ip_adapter/                                # 模型、注意力处理器、Resampler
training/
  train_csgo_baseline.py                    # 基线训练
  train_csgo_improved.py                    # 改进版训练
  style_transfer_dataset.py                # 数据加载与预处理
  checkpoint_utils.py                      # 适配器保存、加载及恢复
  generate_checkpoint_samples.py           # 固定样本生成
  score_checkpoint_samples.py              # CSD、CAS、LPIPS 评分
  data_tools/
    prepare_style_transfer_dataset.py      # 配对清单与数据划分
    caption_contents.py                    # BLIP 内容描述
tests/                                     # 数据准备、加载与风格损失测试
third_party/
  CSD/                                     # CSD 评测源码
  CLIP/                                    # OpenAI CLIP 源码
checkpoints/                               # 按第 5 节准备的本地权重
data/                                      # 按第 6 节准备的本地数据
outputs/                                   # 运行后生成的日志、权重及图片
```

`checkpoints/`、实际数据和 `outputs/` 是本地运行目录，不需要随代码上传。以下步骤会生成本地配置，不要求保留旧实验产物。

## 4. 环境安装

### 4.1 已运行环境

主实验在 Linux、Python **3.10.22**、PyTorch **2.1.0+cu121**、TorchVision **0.16.0**、CUDA 12.1 上运行，GPU 为单张 NVIDIA RTX A6000（48 GB）。训练及图片生成入口要求可用的 NVIDIA CUDA GPU；仅评分脚本支持 `--device cpu`。

下面的版本和 `requirements.txt` 均依据已运行环境整理。先安装 CUDA 12.1 对应的 PyTorch，再安装其余依赖。本次整理未重新创建干净环境进行完整安装验证。

```bash
conda create -n csgo-course python=3.10.22 -y
conda activate csgo-course

python -m pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121

python -m pip install -r requirements.txt

python -m pip install ./third_party/CLIP
```

PyTorch 安装命令对应其[官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v210)。本节覆盖训练、数据准备与评测流程，未包含可选 Gradio 界面的完整依赖。

### 4.2 检查环境

```bash
python -m pip check
python -c "import torch, torchvision, diffusers, transformers, clip, lpips; print('torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.is_available())"

# 选择一张可用 GPU，后续命令在同一终端执行。
export CUDA_VISIBLE_DEVICES=0
```

只有检测结果 `GPU: True` 时才能启动训练与图片生成。设备编号可按实际机器调整。

## 5. 准备预训练权重

### 5.1 来源与本地目录

| 用途 | 来源 | 本 README 约定的本地路径 |
| --- | --- | --- |
| SDXL 基座 | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | `checkpoints/sdxl/` |
| VAE | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | `checkpoints/vae/` |
| Tile ControlNet | [TTPlanet/TTPLanet_SDXL_Controlnet_Tile_Realistic](https://huggingface.co/TTPlanet/TTPLanet_SDXL_Controlnet_Tile_Realistic) | `checkpoints/controlnet/` |
| CLIP 图像编码器 | [h94/IP-Adapter 的 image_encoder](https://huggingface.co/h94/IP-Adapter/tree/main/sdxl_models/image_encoder) | `checkpoints/IP-Adapter/sdxl_models/image_encoder/` |
| CSGO 初始化权重 | [InstantX/CSGO](https://huggingface.co/InstantX/CSGO) | `checkpoints/CSGO/csgo_4_32.bin` |
| CSD 评分权重 | [tomg-group-umd/CSD-ViT-L](https://huggingface.co/tomg-group-umd/CSD-ViT-L) | `checkpoints/CSD-ViT-L/pytorch_model.bin` |
| DINOv2 评分权重 | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) | `checkpoints/dinov2-large/` |

### 5.2 下载示例

保留模型目录中的配置、分词器等文件。下面使用固定版本 `huggingface-hub` 提供的 `huggingface-cli`：

```bash
mkdir -p checkpoints

huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 \
  --local-dir checkpoints/sdxl \
  --exclude "*.bin" "*.onnx" "*.onnx_data" "*.pb" "*.xml"

huggingface-cli download madebyollin/sdxl-vae-fp16-fix \
  --local-dir checkpoints/vae --exclude "*.bin"

huggingface-cli download h94/IP-Adapter \
  --include "sdxl_models/image_encoder/*" --local-dir checkpoints/IP-Adapter

huggingface-cli download InstantX/CSGO csgo_4_32.bin \
  --local-dir checkpoints/CSGO

huggingface-cli download TTPlanet/TTPLanet_SDXL_Controlnet_Tile_Realistic \
  config.json TTPLANET_Controlnet_Tile_realistic_v2_fp16.safetensors \
  --local-dir checkpoints/controlnet

# 当前加载器按 Diffusers 文件名寻找 ControlNet 权重。
cp -n checkpoints/controlnet/TTPLANET_Controlnet_Tile_realistic_v2_fp16.safetensors \
  checkpoints/controlnet/diffusion_pytorch_model.safetensors

huggingface-cli download tomg-group-umd/CSD-ViT-L pytorch_model.bin \
  --local-dir checkpoints/CSD-ViT-L

huggingface-cli download facebook/dinov2-large \
  --include config.json preprocessor_config.json model.safetensors \
  --local-dir checkpoints/dinov2-large
```

内容描述脚本首次运行会下载 `Salesforce/blip-image-captioning-large`。LPIPS 使用 AlexNet，其骨干权重可能在第一次评分时下载；需要离线运行时应预先完成缓存。模型下载权限与使用条件以各来源说明为准。

## 6. 数据准备

### 6.1 数据来源及布局

使用 [victorkitov/style-transfer-dataset](https://github.com/victorkitov/style-transfer-dataset)。当前实验使用的数据仓库提交为 `9824ed2fe17f4d9a2989d28f3dbf4c654c8c945a`。

```bash
mkdir -p data
git clone https://github.com/victorkitov/style-transfer-dataset.git \
  data/style-transfer-dataset
git -C data/style-transfer-dataset checkout 9824ed2fe17f4d9a2989d28f3dbf4c654c8c945a
```

内容图和风格图在数据仓库中，目标风格化图片需另外从作者提供的[下载目录](https://drive.google.com/drive/folders/1B1_65AI97hBhucQTucze5z84EowA-x2A?usp=sharing)取得。将解压后包含目标图片的目录整理为以下布局，或在准备命令中指定其实际目录：

```text
data/style-transfer-dataset/
├── contents/
│   └── content_1.jpg
├── styles/
│   └── style_1.jpg
├── stylizations/
│   └── content_1___style_1___500.jpg
├── captions.json                  # 后续生成
└── manifests/                     # 后续生成
```

目标图命名为 `content_[ID]___style_[ID]___[SIZE].jpg`。本实验选择 `SIZE=500`；它表示数据集制作时风格图的缩放规格，不是训练分辨率。训练分辨率另设为 512×512。

### 6.2 生成训练与测试清单

```bash
python training/data_tools/prepare_style_transfer_dataset.py \
  --contents-dir data/style-transfer-dataset/contents \
  --styles-dir data/style-transfer-dataset/styles \
  --stylizations-dir data/style-transfer-dataset/stylizations \
  --output-dir data/style-transfer-dataset/manifests \
  --size 500 --seed 42 \
  --held-out-contents 10 --held-out-styles 10 --val-fraction 0.1
```

完整数据包含 50 个内容 ID、50 个风格 ID，共 2500 个配对。预期划分如下：

| 清单文件 | 样本数 | 用途 |
| --- | --- | --- |
| `train.jsonl` | 1440 | 已见内容、已见风格的训练配对 |
| `val_seen_pair.jsonl` | 160 | 内容和风格 ID 已见，但配对未用于训练 |
| `test_unseen_content.jsonl` | 400 | 未见内容 ID、已见风格 ID |
| `test_unseen_style.jsonl` | 400 | 已见内容 ID、未见风格 ID |
| `test_unseen_both.jsonl` | 100 | 内容与风格 ID 均未见 |

“未见”指本地微调训练集未见。划分脚本固定随机种子，并检查保留 ID 是否泄漏到训练集。清单会写入本机绝对图像路径；换机器或移动数据后，应重新生成清单。

### 6.3 生成内容描述

```bash
python training/data_tools/caption_contents.py \
  --contents-dir data/style-transfer-dataset/contents \
  --output data/style-transfer-dataset/captions.json \
  --model Salesforce/blip-image-captioning-large \
  --batch-size 8 --max-new-tokens 40 --device cuda
```

每张内容图生成一条描述，共 50 条。该脚本会保留已有描述并跳过已完成条目；指定 `--force` 可重新生成。已缓存模型时可添加 `--local-files-only`。

## 7. 生成本机训练配置

仓库中的 A6000 模板采用第 5、6 节约定的本地路径。运行下面的片段生成两份本机配置，之后可按实际存放位置调整：

```bash
python - <<'PY'
from omegaconf import OmegaConf

model_paths = {
    "base_model": "./checkpoints/sdxl",
    "vae": "./checkpoints/vae",
    "controlnet": "./checkpoints/controlnet",
    "image_encoder": "./checkpoints/IP-Adapter/sdxl_models/image_encoder",
    "adapter_checkpoint": "./checkpoints/CSGO/csgo_4_32.bin",
}
templates = {
    "baseline": "configs/baseline_a6000.yaml",
    "improved": "configs/improved_style_stat_all_adapters_a6000.yaml",
}
for variant, template in templates.items():
    cfg = OmegaConf.load(template)
    for key, value in model_paths.items():
        cfg.model[key] = value
    cfg.data.train_manifest = "./data/style-transfer-dataset/manifests/train.jsonl"
    cfg.data.captions = "./data/style-transfer-dataset/captions.json"
    cfg.training.output_dir = f"./outputs/{variant}"
    cfg.training.trainable_scope = "all_adapters"
    cfg.training.seed = 42
    cfg.training.max_train_steps = 5000
    OmegaConf.save(cfg, f"configs/{variant}.local.yaml")
    print(f"Created configs/{variant}.local.yaml")
PY
```

若模型或数据放在其他位置，修改生成后的 YAML 中对应路径。可先检查数据读取：

```bash
python training/style_transfer_dataset.py \
  --manifest data/style-transfer-dataset/manifests/train.jsonl \
  --captions data/style-transfer-dataset/captions.json \
  --resolution 512 --batch-size 1 --num-workers 0
```

## 8. 基线与改进版训练

### 8.1 基线版：去噪 MSE

```bash
python training/train_csgo_baseline.py \
  --config configs/baseline.local.yaml \
  --max-train-steps 5000 --output-dir outputs/baseline
```

### 8.2 改进版：去噪 MSE + 风格统计约束

```bash
python training/train_csgo_improved.py \
  --config configs/improved.local.yaml \
  --max-train-steps 5000 --output-dir outputs/improved
```

两个命令应按顺序运行，或分别指定空闲 GPU。执行后，每个运行目录会生成配置副本、环境记录、训练损失 CSV 和可训练参数清单。每 500 步保存检查点，5000 步权重位于：

```text
outputs/baseline/checkpoints/checkpoint-005000/adapter.bin
outputs/improved/checkpoints/checkpoint-005000/adapter.bin
```

同目录的 `trainer_state.pt` 保存优化器、调度器、混合精度缩放器及随机数状态，用于恢复训练。例如从改进版 2000 步继续：

```bash
python training/train_csgo_improved.py \
  --config configs/improved.local.yaml \
  --output-dir outputs/improved --max-train-steps 5000 \
  --resume outputs/improved/checkpoints/checkpoint-002000
```

`--max-train-steps 5000` 是恢复后的累计目标步数。恢复逻辑不保存 epoch 内的数据迭代位置，不能保证与不中断训练的逐样本访问顺序完全一致。

若只训练投影模块，将两份本地配置中的 `training.trainable_scope` 改为 `projections`，并为其设置独立输出目录。正式基线／改进版比较采用 `all_adapters`。

## 9. 图片生成与评测

### 9.1 评测指标

| 指标 | 比较对象 | 当前代码的计算方式 | 方向 |
| --- | --- | --- | --- |
| CSD | 生成图与风格参考图 | CSD ViT-L 风格分支特征的余弦相似度 | 越高越好 |
| CAS | 生成图与内容原图 | DINOv2 最后一层 patch 特征，逐通道标准化后计算 RMSE | 越低越好 |
| LPIPS | 生成图与配对目标图 | `lpips.LPIPS(net="alex")` 的感知距离 | 越低越好 |

CAS 去掉 CLS token，对每张图、每个通道在 patch 维度独立计算均值和总体标准差，标准差最小值截断为 `1e-6`。本地采用 RMSE 口径，不能未经对齐直接与论文中的其他 CAS 实现比较数值。

CSD 采用 224×224 中心裁剪和 CLIP 标准化；LPIPS 将图像缩放为 512×512 并映射至 `[-1, 1]`。各指标逐图计算，再汇总均值和样本标准差。LPIPS 低表示更接近配对目标图，不保证 CSD 也更高。

### 9.2 定义统一生成与评分命令

以下 Bash 函数串联现有的生成脚本和评分脚本。参数依次为模型版本、清单名称、抽样数量。先定义函数，再执行后续调用：

```bash
evaluate_split() {
  local variant="$1"
  local split_name="$2"
  local sample_count="$3"
  local eval_dir="outputs/eval_${variant}_${split_name}"
  local baseline_dir="outputs/eval_baseline_${split_name}"

  # 在同一划分内复用基线任务已生成的官方图片。
  if [ "$variant" = "improved" ] && [ -d "${baseline_dir}/official" ]; then
    mkdir -p "$eval_dir"
    cp -a "${baseline_dir}/official" "$eval_dir/" || return 1
  fi

  python training/generate_checkpoint_samples.py \
    --config "configs/${variant}.local.yaml" \
    --manifest "data/style-transfer-dataset/manifests/${split_name}.jsonl" \
    --captions data/style-transfer-dataset/captions.json \
    --run-dir "outputs/${variant}" \
    --output-dir "$eval_dir" \
    --checkpoint-steps 5000 --num-samples "$sample_count" \
    --selection-seed 42 --inference-steps 20 --resolution 512 \
    --guidance-scale 10 --content-scale 0.5 --style-scale 1.0 \
    --controlnet-scale 0.6 || return 1

  python training/score_checkpoint_samples.py \
    --metadata "${eval_dir}/metadata.jsonl" \
    --output-dir "${eval_dir}/scores" \
    --csd-repo third_party/CSD \
    --csd-checkpoint checkpoints/CSD-ViT-L/pytorch_model.bin \
    --dinov2-model checkpoints/dinov2-large \
    --local-files-only --device cuda
}
```

生成脚本每次比较官方模型与一个本地运行中的检查点；因此分别调用基线与改进版后，可按相同样本比较三个模型。默认跳过已有图片，已有输出目录应只用于同一组配置和检查点；需要重新生成时使用新的输出目录，或明确添加 `--overwrite`。

### 9.3 验证集：每个模型 20 个样本

在定义函数的同一终端执行，先基线再改进版：

```bash
evaluate_split baseline val_seen_pair 20 && \
evaluate_split improved val_seen_pair 20
```

### 9.4 三类泛化测试：每类、每个模型 50 个样本

```bash
for split_name in test_unseen_content test_unseen_style test_unseen_both; do
  evaluate_split baseline "$split_name" 50 || break
  evaluate_split improved "$split_name" 50 || break
done
```

这些命令按单 GPU 顺序执行。若要遍历基线多个检查点，可直接调用生成脚本，并将 `--checkpoint-steps` 改为 `500 1000 1500 2000 2500 3000 3500 4000 4500 5000`，使用独立输出目录。

### 9.5 运行产物

```text
outputs/eval_<版本>_<清单>/
├── official/                    # 官方模型图片
├── checkpoint-005000/           # 对应本地模型图片
├── selection.json               # 固定抽样 ID
├── metadata.jsonl               # 描述、种子及输入／输出路径
└── scores/
    ├── metrics_per_image.csv    # 逐图 CSD、CAS、LPIPS
    ├── summary.json             # 均值、样本标准差、样本数
    └── recommended_checkpoint.json
```

评分脚本在内容差异不超过官方 CAS 均值 1.05 倍的候选中优先选择最高 CSD，以较低 LPIPS 打破同分；如果没有候选通过内容约束，则回退到全部候选并标记约束未通过。该推荐是在本地候选之间选择，不表示优于官方模型。完整复现抽样还依赖同一数据清单及其行顺序，只有相同随机种子并不足够。

## 10. 随机种子、硬件、训练时间与主要超参数

### 10.1 可复现设置

| 项目 | 设置 |
| --- | --- |
| 训练随机种子 | 42，设置 Python、NumPy、PyTorch CPU／CUDA 随机数种子 |
| 数据加载顺序 | DataLoader 使用种子为 42 的 `torch.Generator` |
| 数据划分种子 | 42；脚本内部派生种子分别处理内容 ID、风格 ID 和已见配对 |
| 评测样本选择种子 | 42 |
| 逐样本生成种子 | `42 + i`，`i` 为抽样后从 0 开始的索引 |
| 硬件 | 单张 NVIDIA RTX A6000，48 GB 显存 |
| 训练数值设置 | FP16 autocast、梯度缩放、可训练参数 FP32、梯度检查点 |

固定种子用于控制随机过程，不保证不同硬件、软件版本或恢复训练过程逐位一致。本地试验只采用一个训练种子，未进行多种子统计验证。

### 10.2 主要超参数

| 超参数 | 基线版 | 改进版 |
| --- | --- | --- |
| 输入／目标分辨率 | 512×512 | 512×512 |
| 内容／风格 token 数 | 4／32 | 4／32 |
| 主实验可训练范围 | `all_adapters` | `all_adapters` |
| 更新步数 | 5000 | 5000 |
| 单步 batch size | 1 | 1 |
| 梯度累积步数 | 4 | 4 |
| 有效 batch size | 4 | 4 |
| 优化器 | AdamW | AdamW |
| 学习率 | `5e-5` | `5e-5` |
| Weight decay | 0.01 | 0.01 |
| Warmup | 100 步，之后保持学习率 | 同左 |
| 最大梯度范数 | 1.0 | 1.0 |
| 文本／内容／风格丢弃率 | 各 0.15，独立采样 | 同左 |
| 训练时 ControlNet 强度 | 1.0 | 1.0 |
| 风格统计损失权重 | 0 | 0.1 |
| 数据增强 | 内容与目标同步随机水平翻转 | 同左 |
| DataLoader workers | 4 | 4 |
| 日志／检查点间隔 | 10／500 步 | 10／500 步 |

推理采用 20 个采样步、CFG 10、内容强度 0.5、风格强度 1.0、ControlNet 强度 0.6；这些值与训练时条件强度分别记录。

### 10.3 已记录训练耗时

| 运行 | 训练范围与步数 | 记录时间 | 计时口径 |
| --- | --- | --- | --- |
| 基线主实验 | 全部适配器，5000 步 | 约 10,458 秒，2.90 小时 | 单次运行最后一条训练日志的累计时间 |
| 改进主实验 | 全部适配器，最终到 5000 步 | 已记录分段时间合计约 11,916 秒，3.31 小时 | 包含恢复训练和重复运行段，不是一次连续 5000 步的纯耗时 |
| 改进最后恢复段 | 从 2000 步继续至 5000 步 | 约 6,979 秒，1.94 小时 | 仅最后一段，不是完整训练时间 |
| 仅投影模块基线 | 500 步 | 约 1,036 秒，17.3 分钟 | 对应短程运行日志 |
| 仅投影模块改进版 | 500 步 | 约 1,079 秒，18.0 分钟 | 对应短程运行日志 |

训练脚本的 `seconds` 从模型与优化器等初始化完成后开始累计，恢复进程会重新计时；上述数字不包括模型下载、初始化和进程间等待，不能直接据此给出严谨的训练速度优劣结论。改进主实验最终采用从 2000 步检查点恢复至 5000 步的权重，连续从头训练命令用于复现实验方案，不保证得到完全相同的权重。

## 11. 测试

在已安装依赖的环境中，从仓库根目录执行：

```bash
python -m unittest discover -s tests -v
```

测试覆盖内容图发现与描述保存、配对数据划分、数据张量及内容／目标对齐，以及潜变量恢复和风格统计损失。测试不下载完整模型，也不运行 GPU 训练。

## 12. 引用

```bibtex
@article{xing2024csgo,
  title={CSGO: Content-Style Composition in Text-to-Image Generation},
  author={Xing, Peng and Wang, Haofan and Sun, Yanpeng and Wang, Qixun and
          Bai, Xu and Ai, Hao and Huang, Renyuan and Li, Zechao},
  journal={arXiv preprint arXiv:2408.16766},
  year={2024}
}
```

使用 CSD 风格评测时，也请引用其[原论文 Measuring Style Similarity in Diffusion Models](https://arxiv.org/abs/2404.01292)，并保留所使用数据和第三方模型的来源信息。
