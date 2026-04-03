# SceneTTS-Bench 论文开源版仓库设计

## 1. 目标

将源项目 `ISCOT` 中与 SceneTTS-Bench 论文开源直接相关的能力，整理为一个可独立发布到 GitHub 的仓库 `SceneTTS-Bench-Eval`。

目标仓库面向论文读者与外部研究者，应满足以下要求：

- 提供可公开的数据准备逻辑。
- 保留合成数据生成逻辑。
- 提供统一的 `parsed -> tts_ready` 构建链路。
- 提供 Task 1 / Task 2 / Task 4 的自动评测代码。
- 明确说明如何接入外部 TTS 后端生成音频。
- 明确说明 benchmark 数据托管在 Hugging Face。
- 不暴露任何私人 key、私有路径、私有服务配置或内部运行习惯。

本次整理不修改论文主文稿文件。

## 2. 非目标

以下内容不纳入首版开源仓库：

- 各家 TTS 后端的具体生成实现。
- 内部实验脚本、临时产物、日志、缓存和大体积输出目录。
- 与论文开源无直接关系的 reporting / plotting 扩展流程。
- 私有或不可公开的数据副本。

## 3. 开源边界

### 3.1 保留的能力

保留两条主链路：

1. 数据准备链路
   - `Stage1`：真实 / 合成场景生成与结构化解析。
   - `Stage3`：`parsed -> tts_ready` 标准化。
   - `Stage4`：基于 voice bank 的参考音色回填。
   - 各后端输入 JSON 的标准化物料生成。

2. 自动评测链路
   - Task 1：音色一致性评测。
   - Task 2：情感张力 / under-acting 评测。
   - Task 4：语速与节奏连贯性评测。

### 3.2 不保留的能力

- `benchmark/generators/*`
- `benchmark/parts/generation.py`
- `benchmark/parts/reporting.py`
- 各类实验性脚本、临时目录、输出结果目录

## 4. 源代码抽取范围

### 4.1 直接迁移并重组的模块

来自 `ISCOT` 的以下模块需要被迁移，并按新仓库结构重组：

- `benchmark/parts/data_task_building.py`
- `benchmark/parts/evaluation.py`
- `benchmark/parts/norm_instruct.py`
- `benchmark/evaluators/*`
- `benchmark/data/protocol.py`
- `benchmark/task4_dual_track.py`
- `benchmark/reporting/*`
- `benchmark/paths.py`
- `benchmark/stages/common.py`
- `legacy/stage1.py`
- `legacy/stage3.py`
- `legacy/stage3_cosyvoice.py`
- `legacy/stage4.py`
- `legacy/stage4_apply_report_to_cosyvoice.py`
- `legacy/stage6.py`
- `legacy/stage7.py`

### 4.2 需要额外清理的内容

迁移时必须清理以下问题：

- 硬编码私有绝对路径。
- 默认依赖的本地缓存目录。
- 默认依赖的内部 HTTP 服务地址。
- 任何明文 token、key、cookie、鉴权头、账号信息。
- README / 代码注释 / 示例命令中的私人目录结构。

## 5. 目标仓库结构

目标采用“数据准备”和“评测”分层的独立仓库结构：

```text
secenetts-bench-eval/
  README.md
  LICENSE
  .gitignore
  pyproject.toml
  requirements.txt
  src/scenetts_bench/
    cli/
      build_data.py
      evaluate.py
      inspect_manifest.py
    data/
      protocol.py
      builders.py
      prompt_normalization.py
      voicebank.py
    eval/
      base.py
      common.py
      timbre_consistency.py
      emotion_fidelity.py
      rhythm_continuity.py
      task4_pairing.py
    legacy/
      stage1.py
      stage3.py
      stage3_cosyvoice.py
      stage4.py
      stage4_apply_report_to_cosyvoice.py
      stage6.py
      stage7.py
    reporting/
      manifests.py
    paths.py
  docs/
    data-format.md
    external-tts-integration.md
    reproducibility.md
    superpowers/specs/
      2026-04-03-scenetts-bench-open-source-design.md
  examples/
    demo_input/
    demo_audio/
```

说明：

- `src/scenetts_bench/data` 负责可公开的数据构建与输入物料标准化。
- `src/scenetts_bench/eval` 负责 Task 1 / 2 / 4 的自动评测。
- `src/scenetts_bench/legacy` 只保留当前算法仍依赖的历史实现，不对外宣传为主接口。
- `docs/` 用于补齐开源说明，而不是把细节埋在 README 中。

## 6. 数据准备链路设计

### 6.1 输入与中间格式

公开仓库中保留以下关键格式：

- `scripts/`：原始剧本或合成剧本。
- `parsed/`：结构化场景 JSON。
- `tts_ready/`：供不同 TTS 后端消费的标准化 JSON。
- `audio/`：外部后端生成后的音频目录。

### 6.2 需要保留的逻辑

数据准备链路必须保留以下逻辑：

- 合成场景生成逻辑。
- `tension_target` 的生成与透传。
- Task 4 分组字段生成与透传。
- 后端相关 prompt / instruct 字段标准化。
- voice bank 匹配后的 `ref_wav` / `ref_text` 回填。

### 6.3 对外暴露方式

开源版不直接内置完整 benchmark 数据，只在 README 中说明数据托管位置：

- Hugging Face 数据集：`https://huggingface.co/datasets/isabeth/SceneTTS-Bench`

仓库内只保留：

- 最小 demo 输入。
- 数据格式说明。
- 从公开数据集下载与放置数据的说明。

## 7. 评测链路设计

### 7.1 Task 1

- 保留音色一致性评测入口。
- 保留与 `stage6` / `stage7` 的兼容调用。
- 输出单脚本 / 单后端的 JSON 与图像结果。

### 7.2 Task 2

- 保留基于情感回归模型的 under-acting 评测。
- 保留当模型不可用时的 heuristic fallback。
- 明确外部依赖与模型下载行为。

### 7.3 Task 4

- 保留基于 VAD + ASR 的语速 / 节奏连贯性评测。
- 支持 `energy` 与 `silero` 两类 VAD 后端。
- 保留缓存逻辑，但默认缓存目录必须改为仓库局部、显式可配置。

## 8. 外部 TTS 后端接入方式

首版仓库不内嵌具体 TTS 后端实现，但必须提供清晰的接入说明。

### 8.1 方式一：离线生成后评测

用户自行读取 `tts_ready/<scene>/<backend>.json`，调用任意 TTS 系统生成音频，并按约定目录落盘：

```text
audio/<scene>/<backend>/*.wav
```

满足目录约定后即可直接运行评测 CLI。

### 8.2 方式二：自定义适配器

文档中提供一个最小 adapter 模板，说明：

- 如何读取 `tts_ready`。
- 如何解析 `ref_wav`、`ref_text`、`emotion`、`instruct_prompt` 等字段。
- 如何把生成结果写回标准音频目录。

说明文档只描述接入协议，不包含第三方后端实现代码。

## 9. 安全与脱敏要求

这是本次整理的硬性约束。

### 9.1 必须删除或改写

- 任何默认指向个人目录的路径。
- 任何默认指向本地服务的敏感 URL。
- 任何示例命令中的私人用户名、私人目录名、内网地址。
- 任何可能间接暴露 key 来源的注释。

### 9.2 允许保留的内容

- 通用的本地 URL 占位符，例如 `http://127.0.0.1:<port>/...`。
- 通过环境变量传入的配置项。
- 公开模型名、公开数据集链接、公开论文链接。

### 9.3 推荐的配置方式

- 使用 CLI 参数覆盖路径与服务地址。
- 使用环境变量传入可选服务配置。
- 在 `.gitignore` 中忽略 `.env`、缓存、输出和本地数据目录。

## 10. 文档要求

首版论文开源仓库至少补齐以下文档：

- `README.md`
  - 项目简介
  - 数据获取方式
  - 数据准备流程
  - 外部 TTS 接入方式
  - 自动评测用法
  - 依赖说明
- `docs/data-format.md`
  - `parsed`
  - `tts_ready`
  - `audio`
  - 输出评测结果格式
- `docs/external-tts-integration.md`
  - 离线生成目录约定
  - 最小 adapter 模板
  - 常见字段解释
- `docs/reproducibility.md`
  - 最小复现实验步骤
  - 可选依赖
  - 公开数据与非公开组件边界

## 11. 实现步骤

### 阶段一：仓库骨架

- 初始化独立 Python 包结构。
- 建立基础配置文件。
- 建立 `.gitignore` 和文档目录。

### 阶段二：数据准备链路迁移

- 迁移 `part_data_task_building` 及直接依赖。
- 重命名模块并修复 import。
- 去除私有路径与默认值。

### 阶段三：评测链路迁移

- 迁移 `part_evaluation` 及直接依赖。
- 重命名模块并修复 import。
- 清理与开源无关的内部耦合。

### 阶段四：文档与样例

- 编写 README。
- 编写数据格式与接入文档。
- 补最小 demo 样例。

### 阶段五：验证

- 验证 CLI 可导入。
- 验证 demo 数据准备链路至少能跑通最小路径。
- 验证评测 CLI 能在最小样例上运行。
- 验证仓库中无明显私人 key / 私有路径泄漏。

## 12. 验收标准

以下条件同时满足，视为本次任务完成：

- 新仓库已形成独立可读的目录结构。
- 数据准备与评测 CLI 可以独立运行。
- README 已明确说明 Hugging Face 数据托管位置。
- README 已明确说明如何对接其它 TTS 后端生成音频。
- 仓库中不存在明显私人 key、私人路径或内部默认配置泄漏。
- 代码、文档和样例足以支持论文中的开源说明落地。
