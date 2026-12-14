# 开发指南

## 1. 环境

要求 Python **3.10 / 3.11 / 3.12**（3.13 暂无部分音频轮子，不建议）。

```bash
git clone <repo> && cd realtime-copilot
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt   # 运行依赖（含 ASR）
pip install -r requirements-dev.txt  # 测试与静态检查（不含 ASR，CI 用这份）
```

> **pip 版本的坑**：若 `pip` 报 `Could not find a version that satisfies ...（from versions: none）`
> 且没有任何重试日志，通常是 pip 自身的网络层问题（离线环境常见）。
> 换用低版本 pip（如 24.x）或 `python -m pip install --index-url ...` 指定索引即可。

## 2. 常用命令

```bash
python run.py                        # 启动图形界面
python run.py --check                # 环境自检（依赖/GPU/设备/话术库/大模型）
python run.py --list-devices         # 列出 WASAPI 设备与索引号
python run.py --no-ui                # 无界面模式，转写直接打控制台（调试首选）
python -m pytest -q                  # 跑测试
python -m pytest tests/test_kb.py -v # 只跑话术库检索
ruff check . && ruff format .        # 静态检查与格式化
```

## 3. 测试策略

**设计原则：测试不需要声卡、GPU、网络、大模型。** 否则 CI 会变成"看天吃饭"。

| 测试文件 | 覆盖 | 关键手法 |
|---|---|---|
| `test_config.py` | 类型容错、非法值夹取、环境变量优先、落盘回读 | 临时目录 + 构造脏 YAML |
| `test_text_utils.py` | 时间戳格式、中文空格处理 | 纯函数表驱动 |
| `test_nlp.py` | 填充词去除、情绪强度排序、非对称平滑 | 只断言**排序**不断言绝对值 |
| `test_kb.py` | 4 种格式解析、去重、命中/歧义/空结果 | 用仓库内真实话术库 |
| `test_audio_dsp.py` | 重采样精度、下混、VAD 切句、强制切分 | 合成信号，**强制能量 VAD** 保证确定性 |
| `test_asr_api.py` | WAV 容器、provider 解析、参数降级、失败安全 | 注入替身客户端，不联网不花钱 |
| `test_pipeline.py` | 命中直出、未命中转 LLM、过期丢弃、降级、导出 | 替身 retriever/LLM + 真实线程 |

### 两个容易写错的测试

1. **VAD 用例必须指定后端。** webrtcvad 对**纯正弦**几乎全判静音（实测 3/66 帧），
   因为它依赖谐波结构。所以：
   - 测切句逻辑 → 强制能量 VAD（`seg._vad = None`），结果确定；
   - 测 webrtcvad 通路 → 用「谐波堆」（f0 的 1~24 次谐波 + 共振峰包络 + AM），
     实测 66/66 帧判为语音。

2. **情绪只断言排序与方向。** 规则打分的绝对值没有意义，有意义的是
   「愤怒 > 不满 > 平静」以及「上升快于回落」。

## 4. 调试手法

| 现象 | 定位方法 |
|---|---|
| 没上屏但日志有转写 | 看 `qa_hits/qa_misses`；多半是命中判定判成 `ambiguous`，属预期行为 |
| 建议一直不出现 | `Q_llm` 是否积压？`llm.min_interval_s` 是否过大？ |
| 丢帧计数飞涨 | CPU 跑不动 ASR：换 `small`/`int8`，或调小 `max_utterance_ms` |
| 客户声被识别两次 | 坐席用了外放，改耳机（无 AEC） |
| 关闭后进程残留 | 检查是否有非 daemon 线程卡在 HTTP；`LLMWorker` 已设 daemon |

日志在 `logs/copilot.log`（4MB × 5 滚动）。`--log-level DEBUG` 可看到每帧切句与检索耗时。

## 5. 打包

```bash
pip install pyinstaller==6.11.1
pyinstaller packaging/realtime-copilot.spec --noconfirm
```

产物 `dist/AgentCopilot/AgentCopilot.exe`（one-folder）。

**必须手动补三样**（CI 里由 workflow 自动完成）：

```powershell
Copy-Item config.example.yaml dist/AgentCopilot/
Copy-Item data/kb dist/AgentCopilot/data/kb -Recurse
New-Item -ItemType Directory dist/AgentCopilot/models
```

为什么是 one-folder 而不是单文件：单文件每次启动解压上百 MB（首启 5~15 秒），
且 ctranslate2 / onnxruntime 的 DLL 在单文件模式下偶发加载失败。

**模型不打进包**：体积（3GB）与授权都不合适，运行时下载到 `models/`，可离线复用。

## 6. CI/CD

| 工作流 | 触发 | 内容 |
|---|---|---|
| `.github/workflows/ci.yml` | push / PR | ruff 静态检查；3.10/3.11/3.12 × ubuntu/windows 跑测试；`run.py --list-devices` 冒烟 |
| `.github/workflows/release.yml` | 打 `v*` tag / 手动 | PyInstaller 打包 → 产物自检 → 压缩 → 上传 artifact → 建 Release |

发布流程：

```bash
git tag v0.1.0
git push origin v0.1.0
```

CI 通过后 `Release` 会产出 `AgentCopilot-0.1.0-win-x64.zip`。

本地无网络时可只跑测试与静态检查（两者都不需要联网）：

```bash
python -m pytest -q && ruff check .
```

## 7. 提交规范

- 提交信息用祈使句，说明**为什么**改（`fix: 命中判定去掉高分例外，避免歧义误判`）。
- 每个修复类提交应附带或更新对应测试；`test_kb.py` 里已固化两个历史缺陷的回归用例。
- 不提交 `config.yaml`、`models/`、`logs/`、`sessions/`、`data/index/`（已在 `.gitignore`）。
