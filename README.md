# TAlice — 角色人格扮演 RL 训练框架

基于 **Qwen3-4B + LoRA + GRPO** 的角色人格对话强化学习训练项目。通过收集角色语料、自动生成训练数据集，使用 GRPO / Dr.GRPO 算法微调模型，使其学会以特定角色的语气、性格和说话风格进行对话。

---

## 目录

- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [一、数据集准备：从语料到训练样本](#一数据集准备从语料到训练样本)
  - [1.1 收集角色语料（创建 txt 文件）](#11-收集角色语料创建-txt-文件)
  - [1.2 运行数据集构建脚本](#12-运行数据集构建脚本)
  - [1.3 脚本输出说明](#13-脚本输出说明)
  - [1.4 语料解析规则（三种格式自动识别）](#14-语料解析规则三种格式自动识别)
- [二、配置人格画像（preset）](#二配置人格画像preset)
  - [2.1 无 preset 模式（最小人设桩）](#21-无-preset-模式最小人设桩)
  - [2.2 有 preset 模式（完整人格画像）](#22-有-preset-模式完整人格画像)
- [三、开始训练](#三开始训练)
  - [3.1 单 GPU 训练](#31-单-gpu-训练)
  - [3.2 双 GPU 训练（DeepSpeed）](#32-双-gpu-训练deepSpeed)
  - [3.3 按角色单独训练](#33-按角色单独训练)
  - [3.4 自定义命令行参数](#34-自定义命令行参数)
- [四、配置文件说明](#四配置文件说明)
- [五、输出结果](#五输出结果)

---

## 项目结构

```
TAlice/
├── main_train.py                 # 训练主入口
├── requirements.txt              # Python 依赖
├── config/
│   ├── config.yaml               # 训练配置文件（模型/RL/奖励/数据/输出）
│   ├── config_loader.py          # 配置加载与校验
│   └── ds_config_zero2.json      # DeepSpeed ZeRO-2 配置
├── docs/
│   ├── firefly.txt               # 流萤 角色语料（原始文本对话）
│   ├── alysia.txt                # 爱莉希雅 角色语料（原始文本对话）
│   ├── build_persona_dataset.py  # 数据集构建脚本 ★
│   └── dataset/                  # 生成的数据集输出目录
│       ├── train.jsonl           # 合并训练集
│       ├── val.jsonl / eval.jsonl# 合并验证集
│       ├── test.jsonl            # 合并测试集
│       ├── firefly/              # 流萤分角色数据集
│       │   ├── train.jsonl
│       │   ├── val.jsonl
│       │   └── test.jsonl
│       └── alysia/               # 爱莉希雅分角色数据集
│           └── ...
├── scripts/
│   ├── train_single_gpu.sh       # 单 GPU 训练脚本
│   ├── train_dual_gpu.sh         # 双 GPU DeepSpeed 训练脚本
│   ├── train_firefly.sh          # 流萤单人设训练脚本
│   └── train_alysia.sh           # 爱莉希雅单人设训练脚本
└── src/
    ├── algorithms/               # RL 算法实现 (GRPO / Dr.GRPO)
    ├── reward/                   # 角色扮演奖励函数（风格/一致性/质量）
    ├── training/                 # 训练器、数据加载、监控
    └── utils/                    # 文本生成、评估指标、可视化
```

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备语料 → 生成数据集（详见第一章）
python docs/build_persona_dataset.py

# 3. 开始训练
bash scripts/train_single_gpu.sh
```

---

## 一、数据集准备：从语料到训练样本

### 1.1 收集角色语料（创建 txt 文件）

在 `docs/` 目录下创建一个 `.txt` 文件，文件名（不含后缀）将作为角色的唯一标识 key。例如 `firefly.txt`，其文件名 `firefly` 就是该角色的 source key。

**语料内容格式非常自由**——将收集到的角色文本对话直接粘贴进去即可，每行一条发言。脚本内置的解析器会自动识别以下三种格式：

```
# 纯对话（每行即角色的一句发言）
不好意思，请帮帮我
你说话好有趣，我才注意到，你是无名客。对不对？

# 带角色名前缀的对话（"角色名: 内容" 或 "角色名：内容"）
流萤：当然啦，星际和平播报前不久才宣传了你们的光辉事迹
开拓者：是吗？我还以为没人关注我们呢。

# 带引号的对话（「...」 / 『...』 / "..."）
「我还知道，你们经常在银河各地到处旅行」
「你是受家族邀请来的吧？」
```

> **提示**：语料可以来自游戏台词、同人文本、角色 Wiki 等任何来源。脚本会自动过滤纯旁白/舞台提示（如 `（他转身离开）`）和过短的发言。

### 1.2 运行数据集构建脚本

将 txt 文件放入 `docs/` 后，执行：

```bash
# 默认参数运行（处理 docs/*.txt，输出到 docs/dataset/）
python docs/build_persona_dataset.py

# 自定义参数
python docs/build_persona_dataset.py \
    --input-dir docs \              # 语料目录
    --out-dir docs/dataset \        # 数据集输出目录
    --glob "*.txt" \                # 文件匹配模式
    --ratios 0.7 0.15 0.15 \       # train/val/test 切分比例
    --min-chars 3 \                 # 最短发言字符数（过滤噪声行）
    --seed 42                       # 随机种子（保证可复现）
```

**脚本做了什么：**

1. 扫描 `--input-dir` 下匹配 `--glob` 的所有 `.txt` 文件（自动跳过 `.md` 文档和自身）
2. 对每个 txt 文件，解析出角色发言列表
3. 自动查找 `presets/` 目录下对应的人格画像 JSON（匹配规则见第二章），构造 system prompt
4. 每条发言构造成 `(prompt, answer)` 训练样本：
   - `prompt` = 人设块 + 模拟用户 turn + 角色扮演指令
   - `answer` = 角色原句（作为 ground-truth）
5. 去重后，按角色分层切分为 train / val / test 三个集合
6. 输出 JSONL 文件

### 1.3 脚本输出说明

运行成功后，`docs/dataset/` 下的目录结构：

```
docs/dataset/
├── train.jsonl          # 合并训练集（所有角色混合，可直接投喂训练）
├── val.jsonl            # 合并验证集
├── test.jsonl           # 合并测试集
├── eval.jsonl           # eval = val 的别名，方便配置中引用
├── firefly/             # ── 以下为分角色独立数据集 ──
│   ├── train.jsonl      #   仅含该角色的训练样本
│   ├── val.jsonl
│   └── test.jsonl
└── alysia/
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl
```

**每条样本的 JSON 结构：**

```json
{
  "prompt": "你现在扮演「流萤」。\n你是流萤，一个表面上是鸢尾花家系艺者、实际上是星核猎手萨姆的女孩...\n\n对方对你说：和我说说话吧。\n\n请以该角色的身份，用符合其性格与语气的方式，自然地回应一句。",
  "answer": "不愧是无名客，但对我来说，家族的万众一心铸就了它",
  "tools": [],
  "task": "persona_roleplay",
  "source": "firefly",
  "character": "流萤",
  "context": "和我说说话吧。"
}
```

| 字段 | 说明 |
|------|------|
| `prompt` | 自包含的角色扮演指令，已内嵌人设，可直接透传给模型 |
| `answer` | 角色在该语境下的原始台词，作为 reward 的 ground-truth |
| `source` | 角色 key（来自文件名），用于分层切分 |
| `character` | 角色中文展示名 |
| `context` | 模拟的用户 turn / 情景原文 |

### 1.4 语料解析规则（三种格式自动识别）

脚本按优先级逐行解析，无需预处理语料：

| 优先级 | 格式 | 示例 | 解析行为 |
|--------|------|------|----------|
| 1 | 命名对话 | `流萤：今天天气真好` | 提取冒号后内容作为发言 |
| 2 | 引号对话 | `「我才不是偷渡犯呢」` | 提取引号内内容作为发言 |
| 3 | 段落回退 | `今天没演出，向导工作也不是时时都有嘛` | 整行作为发言 |

**自动过滤：**
- 纯旁白/舞台提示（整行被括号包裹，如 `（他叹了口气）`）
- 过短行（字符数 < `--min-chars`，默认 3）
- 重复发言（同角色内去重）

**上下文还原：** 对于含多句的行，脚本会尝试将首句识别为"抛给角色的情景/问题"，其余作为角色回复，从而构造出 `(context, response)` 对。

---

## 二、配置人格画像（preset）

生成训练样本时，每个角色需要一个"人设块"（persona block），作为 prompt 的前缀注入。脚本支持两种模式：

### 2.1 无 preset 模式（最小人设桩）

如果 `presets/` 目录**不存在**，或者找不到与角色匹配的 JSON 文件，脚本会自动生成一个最小化的人设桩：

```
你现在扮演「流萤」。请始终以第一人称、保持该角色一贯的语气、
用词习惯和情绪基调说话，不要跳出角色，不要解释你是 AI。
```

这足以让模型知道自己在扮演某个角色，但缺少详细的人设描述。**收集更多语料后，建议补全 preset 以获得更好的训练效果。**

### 2.2 有 preset 模式（完整人格画像）

在项目根目录创建 `presets/` 目录，为每个角色放置一个 JSON 文件。文件名随意，脚本会通过别名自动匹配。

**匹配规则：** 脚本根据 txt 文件名（source key）查找 preset，支持别名映射：

```python
PRESET_ALIASES = {
    "firefly": ["流萤", "liuying", "firefly", "萨姆"],
    "alysia":  ["爱莉希雅", "alysia", "elysia"],
}
```

**添加新角色时**，在 `docs/build_persona_dataset.py` 顶部的 `PRESET_ALIASES` 和 `DISPLAY_NAMES` 字典中补充对应条目。

**Preset JSON 格式示例：**

```json
{
  "name": "流萤",
  "source_summary": "崩坏：星穹铁道 — 流萤角色语料",
  "character_profile": {
    "display_name": "流萤",
    "core_traits": ["温柔且真诚", "外柔内刚", "渴望平凡", "对生死淡然却珍视当下"],
    "speech_style": "说话时语气温柔、礼貌，常带敬语...",
    "common_phrases": ["对不起，我…", "唉，谢谢。", "没关系的。"],
    "background": "你是流萤，表面上是鸢尾花家系艺者、实际上是星核猎手萨姆的女孩..."
  },
  "system_prompt_blocks": {
    "identity": "你是流萤，一个患有失熵症却依然热爱世界的女孩...",
    "speech_rules": "- 说话温柔礼貌，常带敬语\n- 情绪波动时通过语气词自然流露..."
  }
}
```

脚本会将这些字段组装成完整的人设 prompt 块，注入到每条训练样本中。

---

## 三、开始训练

生成数据集后，使用 `main_train.py` 启动训练。项目已提供多种启动脚本。

### 3.1 单 GPU 训练

适用于 A100-80G / A6000 / RTX 4090 等 ≥24GB 显存的单卡：

```bash
bash scripts/train_single_gpu.sh
```

关键参数（可编辑脚本修改）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODEL` | `Qwen/Qwen3-4B` | 基础模型 |
| `ALGO` | `grpo` | RL 算法（可选 `dr_grpo`） |
| `LR` | `2e-5` | 学习率 |
| `EPOCHS` | `5` | 训练轮数 |
| `BATCH_SIZE` | `4` | 每卡 batch size |
| `GROUP_SIZE` | `8` | GRPO 每组生成 K 条回复 |
| `LORA_R` | `64` | LoRA 秩 |
| `MAX_NEW_TOKENS` | `128` | 生成最大 token 数 |

> **⚡ 实测建议**：本人使用 **单机双卡 A100-80G × 2** 训练 Qwen3-4B，跑 **3 个 epoch 大约需要 16~20 小时**。GRPO 每步需生成 K=8 条回复并计算 reward，生成阶段耗时占比较大，建议预留充足的训练时间。显存低于 80GB 的卡（如 A6000/4090）建议减少 `GROUP_SIZE` 或 `BATCH_SIZE` 以避免 OOM。

### 3.2 双 GPU 训练（DeepSpeed）

```bash
bash scripts/train_dual_gpu.sh
```

使用 DeepSpeed ZeRO-2 将优化器状态分片到两张 GPU，配置见 `config/ds_config_zero2.json`。推荐使用 **2 × A100-80G**，性能和稳定性最佳。

### 3.3 按角色单独训练

如果只想训练**单个角色**（适用小数据集、单一人格场景）：

```bash
# 仅训练流萤
bash scripts/train_firefly.sh

# 仅训练爱莉希雅
bash scripts/train_alysia.sh
```

单人设训练脚本会：
- 使用 `docs/dataset/<角色名>/train.jsonl` 作为训练数据（而非合并集）
- 使用 `docs/dataset/<角色名>/val.jsonl` 作为验证数据
- 适当增加 epochs（小数据集多跑几轮）

### 3.4 自定义命令行参数

所有配置项都可通过命令行覆盖，无需修改配置文件：

```bash
# 调整超参数
python main_train.py --config config/config.yaml \
    --lr 1e-5 \
    --epochs 10 \
    --group-size 16 \
    --batch-size 2 \
    --seed 123

# 指定数据文件
python main_train.py \
    --train-file ./docs/dataset/firefly/train.jsonl \
    --eval-file ./docs/dataset/firefly/val.jsonl

# 使用 Dr.GRPO 算法
python main_train.py --algo dr_grpo

# 启用 wandb 日志
python main_train.py --wandb

# 指定不同的基础模型
python main_train.py --model Qwen/Qwen2.5-7B-Instruct
```

---

## 四、配置文件说明

训练的核心配置在 `config/config.yaml` 中，主要板块：

| 配置块 | 说明 |
|--------|------|
| `model` | 基础模型、LoRA 参数、量化设置、序列长度 |
| `rl.grpo` | GRPO 算法参数（group_size, clip_epsilon, KL 系数等） |
| `rl.dr_grpo` | Dr.GRPO 算法参数（动态 reward 归一化、自适应 KL） |
| `optimizer` | 优化器、学习率、调度器、warmup |
| `training` | epoch 数、batch size、混合精度、生成参数 |
| `data` | 训练/验证数据文件路径 |
| `reward` | 奖励函数权重（风格/一致性/质量惩罚） |
| `monitoring` | 日志间隔、TensorBoard/WandB 设置 |
| `deepspeed` | DeepSpeed 启用开关及配置文件 |
| `output` | checkpoint / 日志 / 图表输出路径 |

---

## 五、输出结果

训练完成后，输出目录默认为 `./outputs/`：

```
outputs/
├── checkpoints/
│   └── inference/           # 最终合并好的推理模型（LoRA 权重已融合）
├── logs/                    # 训练日志
├── plots/                   # 奖励曲线、Loss 曲线等可视化图表
└── tensorboard/             # TensorBoard 事件文件
```

监控的训练指标包括：
- **Reward**：风格相似度、角色一致性、回复质量
- **KL Divergence**：防止模型偏离基础模型太远
- **Accuracy**：生成回复与角色真实台词的匹配度
- **Gradient Norm**：梯度裁剪前的范数

启动 TensorBoard 查看训练曲线：

```bash
tensorboard --logdir outputs/tensorboard
```

---

## License

本项目仅供学习和研究使用。
