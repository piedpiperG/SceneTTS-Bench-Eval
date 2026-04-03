# SceneTTS-Bench 开源仓库实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 将 `ISCOT` 中与 SceneTTS-Bench 论文开源相关的数据准备与自动评测代码迁移到独立仓库，并补齐可公开发布所需的包结构、文档、样例与脱敏配置。

**架构：** 新仓库采用 `src/scenetts_bench/` 单包结构，分为 `data`、`eval`、`legacy`、`reporting`、`cli` 五层。数据准备链路保留 `Stage1/3/4 + tts_ready` 标准化，评测链路保留 Task 1 / 2 / 4；各家 TTS 后端只保留接入协议与目录约定，不迁移具体生成实现。

**技术栈：** Python 3、标准库、NumPy、Requests、Librosa、Transformers（可选）、Torch/Torchaudio（可选）、Pytest

---

## 文件结构

### 新建文件

- `pyproject.toml`
- `requirements.txt`
- `README.md`
- `LICENSE`
- `src/scenetts_bench/__init__.py`
- `src/scenetts_bench/paths.py`
- `src/scenetts_bench/io.py`
- `src/scenetts_bench/schemas.py`
- `src/scenetts_bench/legacy.py`
- `src/scenetts_bench/reporting/__init__.py`
- `src/scenetts_bench/reporting/manifests.py`
- `src/scenetts_bench/data/__init__.py`
- `src/scenetts_bench/data/protocol.py`
- `src/scenetts_bench/data/builders.py`
- `src/scenetts_bench/data/prompt_normalization.py`
- `src/scenetts_bench/data/voicebank.py`
- `src/scenetts_bench/eval/__init__.py`
- `src/scenetts_bench/eval/base.py`
- `src/scenetts_bench/eval/common.py`
- `src/scenetts_bench/eval/task4_pairing.py`
- `src/scenetts_bench/eval/timbre_consistency.py`
- `src/scenetts_bench/eval/emotion_fidelity.py`
- `src/scenetts_bench/eval/rhythm_continuity.py`
- `src/scenetts_bench/cli/__init__.py`
- `src/scenetts_bench/cli/build_data.py`
- `src/scenetts_bench/cli/evaluate.py`
- `src/scenetts_bench/cli/inspect_manifest.py`
- `src/scenetts_bench/legacy/stage1.py`
- `src/scenetts_bench/legacy/stage3.py`
- `src/scenetts_bench/legacy/stage3_cosyvoice.py`
- `src/scenetts_bench/legacy/stage4.py`
- `src/scenetts_bench/legacy/stage4_apply_report_to_cosyvoice.py`
- `src/scenetts_bench/legacy/stage6.py`
- `src/scenetts_bench/legacy/stage7.py`
- `docs/data-format.md`
- `docs/external-tts-integration.md`
- `docs/reproducibility.md`
- `examples/demo_input/README.md`
- `examples/demo_audio/README.md`
- `tests/conftest.py`
- `tests/test_cli_build_data.py`
- `tests/test_cli_evaluate.py`
- `tests/test_task4_pairing.py`
- `tests/test_task4_rate_unit.py`
- `tests/test_task4_vad_summary.py`

### 修改文件

- `.gitignore`

## 任务 1：建立独立仓库骨架

**文件：**
- 创建：`pyproject.toml`
- 创建：`requirements.txt`
- 创建：`LICENSE`
- 创建：`src/scenetts_bench/__init__.py`
- 创建：`src/scenetts_bench/paths.py`
- 创建：`src/scenetts_bench/io.py`
- 创建：`src/scenetts_bench/schemas.py`
- 修改：`.gitignore`
- 测试：`python -m pytest tests/test_cli_build_data.py -q`

- [ ] 步骤 1：编写基础测试，验证包与 CLI 入口可导入
- [ ] 步骤 2：运行测试，确认在缺少包骨架时失败
- [ ] 步骤 3：补齐 Python 包与基础配置
- [ ] 步骤 4：补齐 `.gitignore`，忽略数据、输出、缓存、环境文件和工作树目录
- [ ] 步骤 5：重新运行基础测试，确认导入通过
- [ ] 步骤 6：提交一次骨架初始化 commit

## 任务 2：迁移公共基础设施与 manifest 逻辑

**文件：**
- 创建：`src/scenetts_bench/legacy.py`
- 创建：`src/scenetts_bench/reporting/__init__.py`
- 创建：`src/scenetts_bench/reporting/manifests.py`
- 创建：`src/scenetts_bench/data/protocol.py`
- 创建：`tests/test_cli_build_data.py`
- 测试：`python -m pytest tests/test_cli_build_data.py -q`

- [ ] 步骤 1：编写失败测试，覆盖 manifest 路径与基础协议对象构建
- [ ] 步骤 2：运行测试，确认因模块缺失或导入失败而失败
- [ ] 步骤 3：迁移 `legacy`、`io`、`schemas`、`reporting`、`protocol` 所需最小代码
- [ ] 步骤 4：将 import 全部改到 `scenetts_bench.*`
- [ ] 步骤 5：重跑测试，确认公共基础层可用
- [ ] 步骤 6：提交一次基础设施迁移 commit

## 任务 3：迁移数据准备链路

**文件：**
- 创建：`src/scenetts_bench/data/builders.py`
- 创建：`src/scenetts_bench/data/prompt_normalization.py`
- 创建：`src/scenetts_bench/data/voicebank.py`
- 创建：`src/scenetts_bench/cli/build_data.py`
- 创建：`src/scenetts_bench/legacy/stage1.py`
- 创建：`src/scenetts_bench/legacy/stage3.py`
- 创建：`src/scenetts_bench/legacy/stage3_cosyvoice.py`
- 创建：`src/scenetts_bench/legacy/stage4.py`
- 创建：`src/scenetts_bench/legacy/stage4_apply_report_to_cosyvoice.py`
- 创建：`tests/test_cli_build_data.py`
- 测试：`python -m pytest tests/test_cli_build_data.py -q`

- [ ] 步骤 1：为 `build_data` parser 和 prompt 标准化写失败测试
- [ ] 步骤 2：运行测试，确认失败原因是数据链路尚未迁移
- [ ] 步骤 3：迁移 `norm_instruct` 相关逻辑到 `prompt_normalization.py`
- [ ] 步骤 4：迁移 `data_task_building.py` 到 `builders.py`，拆掉私有默认路径
- [ ] 步骤 5：将 voice bank 解析逻辑独立到 `voicebank.py`
- [ ] 步骤 6：迁移 Stage1/3/4 兼容入口到 `src/scenetts_bench/legacy/`
- [ ] 步骤 7：新增 `build_data` CLI，对外只暴露公开可用参数
- [ ] 步骤 8：重跑测试，确认 CLI parser 和关键构建函数可用
- [ ] 步骤 9：提交一次数据准备链路迁移 commit

## 任务 4：迁移评测链路

**文件：**
- 创建：`src/scenetts_bench/eval/base.py`
- 创建：`src/scenetts_bench/eval/common.py`
- 创建：`src/scenetts_bench/eval/task4_pairing.py`
- 创建：`src/scenetts_bench/eval/timbre_consistency.py`
- 创建：`src/scenetts_bench/eval/emotion_fidelity.py`
- 创建：`src/scenetts_bench/eval/rhythm_continuity.py`
- 创建：`src/scenetts_bench/eval/__init__.py`
- 创建：`src/scenetts_bench/cli/evaluate.py`
- 创建：`src/scenetts_bench/legacy/stage6.py`
- 创建：`src/scenetts_bench/legacy/stage7.py`
- 创建：`tests/test_cli_evaluate.py`
- 创建：`tests/test_task4_pairing.py`
- 创建：`tests/test_task4_rate_unit.py`
- 创建：`tests/test_task4_vad_summary.py`
- 测试：`python -m pytest tests/test_cli_evaluate.py tests/test_task4_pairing.py tests/test_task4_rate_unit.py tests/test_task4_vad_summary.py -q`

- [ ] 步骤 1：先迁入 Task4 相关轻量测试，确认重命名后会失败
- [ ] 步骤 2：迁移 `task4_dual_track.py` 到 `task4_pairing.py`
- [ ] 步骤 3：迁移 `base.py`、`common_tts.py`、三个 evaluator
- [ ] 步骤 4：迁移 `parts/evaluation.py` 到 `cli/evaluate.py`，改为包内入口
- [ ] 步骤 5：迁移 `stage6.py`、`stage7.py` 所需兼容实现
- [ ] 步骤 6：将默认 ASR / 缓存 / 输出路径改为显式参数或安全默认值
- [ ] 步骤 7：补 `tests/test_cli_evaluate.py`，覆盖 `--workers` 和 evaluator cache 行为
- [ ] 步骤 8：运行整组评测测试，确认通过
- [ ] 步骤 9：提交一次评测链路迁移 commit

## 任务 5：文档、样例与脱敏

**文件：**
- 创建：`README.md`
- 创建：`docs/data-format.md`
- 创建：`docs/external-tts-integration.md`
- 创建：`docs/reproducibility.md`
- 创建：`examples/demo_input/README.md`
- 创建：`examples/demo_audio/README.md`
- 修改：`.gitignore`
- 测试：`rg -n "apikey|api_key|secret|cookie|Authorization|SCENETTS_BENCH_AZURE_OPENAI_API_KEY" .`

- [ ] 步骤 1：编写 README，说明 Hugging Face 数据地址和仓库能力边界
- [ ] 步骤 2：编写数据格式文档，覆盖 `parsed`、`tts_ready`、`audio` 与输出结果
- [ ] 步骤 3：编写外部 TTS 接入文档，提供离线生成约定和最小 adapter 模板
- [ ] 步骤 4：编写复现文档与 demo 说明
- [ ] 步骤 5：补齐 `.gitignore` 的开源忽略项
- [ ] 步骤 6：运行敏感信息扫描并修复命中项
- [ ] 步骤 7：提交一次文档与脱敏 commit

## 任务 6：仓库远端与最终验证

**文件：**
- 修改：`README.md`
- 测试：`python -m pytest -q`
- 测试：`python -m scenetts_bench.cli.build_data --help`
- 测试：`python -m scenetts_bench.cli.evaluate --help`
- 测试：`git remote -v`
- 测试：`git status --short`

- [ ] 步骤 1：配置 GitHub 远端 `https://github.com/piedpiperG/SceneTTS-Bench-Eval.git`
- [ ] 步骤 2：运行全量测试
- [ ] 步骤 3：运行两个 CLI 的 `--help` 验证入口
- [ ] 步骤 4：再次运行敏感信息扫描，确认无私人 key / 私有路径残留
- [ ] 步骤 5：检查 git 状态与远端配置
- [ ] 步骤 6：提交最终整理 commit
