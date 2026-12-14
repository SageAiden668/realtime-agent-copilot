# 实时客服坐席辅助（Realtime Agent Copilot）

[![CI](https://github.com/SageAiden668/realtime-agent-copilot/actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Release](https://github.com/SageAiden668/realtime-agent-copilot/actions/workflows/release.yml/badge.svg)](../../actions/workflows/release.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-lightgrey)


通话进行中，在屏幕角落挂一个半透明悬浮窗：上半区实时滚动「客户 / 客服」双色对话流，
下半区给出可以直接念出去的推荐话术和客户情绪条。

- **不装虚拟声卡**：客户声走 WASAPI Loopback 直接抓系统播放，客服声走麦克风，按采集设备区分说话人。
- **本地识别**：faster-whisper 本地推理，音频不出本机。
- **本地知识库优先**：命中话术库直出标准话术（毫秒级）；未命中才调大模型生成。
- **全程多线程 + 有界队列**：UI 只由主线程 `root.after` 更新，不存在跨线程碰控件。

---

## 一、三步跑通（新机器）

### 第 1 步：装环境（约 3 分钟）

需要 **Python 3.10 / 3.11 / 3.12**（3.13 暂无部分音频轮子，不建议）。Windows 10/11 x64。

```bash
cd realtime-copilot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> 想要语义检索（同义改写也能命中），再装一次可选依赖：
> `pip install -r requirements-optional.txt`（会拉 torch，约 2.5GB；不装也能跑，自动退化为纯 BM25）

### 第 2 步：配置（约 1 分钟）

```bash
python -m app.main --list-devices      # 看设备编号
```

首次运行会自动生成 `config.yaml`。打开它，改两处：

```yaml
audio:
  loopback_device: 18   # 客户声：选列表里的 LOOPBACK
  mic_device: 8         # 客服声：选列表里的 INPUT（你的耳机麦克风）

llm:
  provider: deepseek    # openai / deepseek / qwen / ollama / custom
  # api_key 不写在这里，用环境变量：
```

设置密钥（PowerShell）：

```powershell
$env:COPILOT_LLM_API_KEY = "sk-xxxx"
```

想完全本地、数据不出机：

```yaml
llm:
  provider: ollama
  model: qwen2.5:7b     # 先执行：ollama pull qwen2.5:7b
```

### 第 3 步：启动

```bash
python run.py
```

（等价于 `python -m app.main`，两者都能用。）

首次启动会下载 ASR 模型（GPU 档 large-v3 约 3GB，CPU 档 small 约 500MB）到 `models/`，
之后离线可用。窗口出现后：状态栏显示「监听中」即可开始通话。

**验证清单**：让同事在通话软件里说一句话 → 悬浮窗 1~2 秒内出现带时间戳的「客户」行 →
下方出现推荐话术或模型生成建议。

---

## 二、目录结构

```
realtime-copilot/
├─ app/
│  ├─ main.py                    入口 + 装配 + 三种运行模式
│  ├─ config.py                  配置（dataclass 默认值 + YAML 覆盖 + 环境变量）
│  ├─ core/
│  │  ├─ models.py               AudioChunk / Utterance / TranscriptSegment / Suggestion...
│  │  ├─ bus.py                  队列总线 + 丢帧策略 + 运行指标
│  │  ├─ clock.py                单调时钟会话时间基（两路音频可比）
│  │  ├─ lifecycle.py            线程监管与优雅退出
│  │  ├─ orchestrator.py         T5a 建议编排 / T5b 大模型线程（过期丢弃）
│  │  └─ session.py              会话记录与 JSONL/SRT/Markdown 导出
│  ├─ audio/
│  │  ├─ devices.py              WASAPI 设备枚举与选择
│  │  ├─ capture.py              双路采集（回调里只入队，不做重活）
│  │  ├─ resample.py             抗混叠降采样 / 下混 / 电平
│  │  └─ vad.py                  webrtcvad 端点检测 + 分段流水线线程
│  ├─ asr/
│  │  ├─ engine.py               faster-whisper 封装 + CUDA→CPU 自动降级
│  │  └─ worker.py               单线程串行转写 + 幻觉过滤
│  ├─ nlp/
│  │  ├─ normalize.py            口语去填充词 / 分词
│  │  └─ emotion.py              文本规则 + 声学特征 → 情绪分
│  ├─ kb/
│  │  ├─ loader.py               md/txt/csv/json 四种格式
│  │  ├─ index.py                自研 BM25（倒排）+ BGE 向量 + RRF 融合
│  │  └─ retriever.py            命中判定（阈值 + top1/top2 间隔）
│  ├─ llm/
│  │  ├─ client.py               OpenAI 兼容客户端（云端 / Ollama 同一套）
│  │  └─ prompts.py              提示词与降级话术
│  ├─ ui/
│  │  ├─ window.py               无边框置顶半透明窗 + 拖拽 + 穿透 + 热键
│  │  ├─ widgets.py              对话流 / 话术卡 / 情绪条 / 状态栏
│  │  ├─ theme.py                深色主题（整窗 alpha 下的可读性取舍）
│  │  └─ settings_dialog.py      设备选择 / 重建索引 / 导出会话
│  └─ utils/                     日志、文本与时间格式化
├─ data/kb/示例话术.md            示例话术库（直接替换成你们的）
├─ tests/                        单元测试（不需要声卡/GPU/网络）
│  ├─ test_config.py             配置容错与夹取
│  ├─ test_kb.py                 解析 + 命中/歧义判定（含历史缺陷回归）
│  ├─ test_audio_dsp.py          重采样精度 + VAD 切句
│  ├─ test_pipeline.py           编排 / 降级 / 过期丢弃 / 导出
│  ├─ test_nlp.py                文本归一化 + 情绪
│  └─ test_text_utils.py         时间戳格式化
├─ docs/
│  ├─ ARCHITECTURE.md            线程模型、数据契约、三个必踩的坑
│  └─ DEVELOPMENT.md             环境、调试、打包、发布
├─ packaging/realtime-copilot.spec  PyInstaller 打包配置
├─ .github/workflows/
│  ├─ ci.yml                     静态检查 + 3 平台矩阵测试 + 冒烟
│  └─ release.yml                打包 Windows 免安装版并发布 Release
├─ run.py                        入口（等价于 python -m app.main）
├─ pyproject.toml                打包元数据 + ruff/pytest 配置
├─ requirements.txt              运行依赖
├─ requirements-dev.txt          测试依赖（CI 用，不含 ASR）
├─ CHANGELOG.md
├─ models/                       模型缓存（自动创建）
├─ logs/  sessions/              运行日志与会话导出（自动创建）
├─ config.example.yaml
└─ README.md
```

---

## 三、数据流与线程模型

```
客户声(系统渲染) ──Loopback──┐                    ┌─ 命中 ─→ 标准话术 ──┐
                            ├→ 有界队列 → VAD 分段 ┼─ 未命中 → 大模型 ──┤→ UI 队列 → root.after(50) → 悬浮窗
客服声(麦克风) ───采集──────┘      ↓ 16k/mono      └─ 情绪判定 ─────────┘
                              faster-whisper（单线程串行）
```

| 线程 | 职责 | 关键约束 |
|---|---|---|
| T1 / T2 | PortAudio 采集回调 | 只做下混 + 入队，绝不阻塞 |
| T3a / T3b | 重采样 + VAD 分段（每路一个） | webrtcvad 30ms 帧 |
| T4 | ASR 转写 | **单线程**，GPU 上下文不可并发 |
| T5a | 建议编排 | 命中知识库立即上屏，不阻塞 |
| T5b | 大模型调用 | 并发 1、节流 2s、**过期结果丢弃** |
| 主线程 | UI 渲染 | 只读队列，`root.after(50)` 轮询 |

**背压**：音频队列满 → 丢最旧帧（实时性优先于完整性）；大模型队列满 → 丢最旧任务。
延迟预算：命中路径约 1.0~1.7s，未命中路径约 1.8~4.2s（客户停顿 → 建议上屏）。

---

## 四、知识库格式

推荐 Markdown，运营最好维护。`##` 标题写**客户会怎么说**，正文写**坐席说什么**：

```markdown
## 我不想交了，我要退保
标签：退保,保全,犹豫期

您的心情我完全理解。退保是您的权利，我先帮您确认当前现金价值……

- 先说"可以退"，不要一上来挽留
- 确认是否在犹豫期内
```

同时支持：
- `.txt`：空行分块，首行问题、其余答复
- `.csv`：表头 `question,answer,tags`
- `.json`：`[{"question": "...", "answer": "...", "tags": ["..."]}]`

改完在设置面板点「重建索引」，或重启程序。

**命中判定**不是「有结果就算命中」，而是同时满足：置信度 ≥ `hit_threshold`，且 top1 与 top2
有明显间隔。相近的两条话术（如「退保流程」与「退保损失」）会被判为歧义 → 交给大模型，
因为拿到一条半对的话术比没有问题更糟。

---

## 五、配置项说明

| 键 | 说明 | 建议 |
|---|---|---|
| `audio.loopback_device` | 客户声设备编号 | `--list-devices` 里的 LOOPBACK |
| `audio.mic_device` | 客服声设备编号 | 耳机麦克风，别选内置阵列麦 |
| `audio.hangover_ms` | 尾静音判句结束 | 500；噪声大调到 700 |
| `audio.min_utterance_ms` | 短于此丢弃 | 800；误吞短句调到 500 |
| `asr.backend` | `local` 本地推理 / `api` 在线接口 | 下不到模型或没显卡时用 `api` |
| `asr.device` | `auto/cuda/cpu` | `auto`：有卡用卡，无卡降 CPU |
| `asr.cpu_model` | 无 GPU 时自动降级模型 | `small`（`medium` 更准但慢一倍） |
| `kb.hit_threshold` | 命中阈值 | 0.55；误命中多调到 0.65 |
| `kb.enable_vectors` | 语义检索开关 | 装了可选依赖才有效 |
| `llm.provider` | 模型来源 | `deepseek` / `ollama` / `qwen` / `openai` / `custom` |
| `llm.min_interval_s` | 两次调用最小间隔 | 2.0，防止刷屏与费用失控 |
| `ui.alpha` | 整窗透明度 | 0.90~0.96（低于 0.85 文字开始难认） |

环境变量优先于配置文件：`COPILOT_LLM_API_KEY`、`COPILOT_LLM_PROVIDER`、`COPILOT_LLM_MODEL`、
`COPILOT_LLM_BASE_URL`、`COPILOT_ASR_MODEL`。

**快捷键**：`Ctrl+Alt+H` 折叠/展开，`Ctrl+Alt+T` 鼠标穿透（穿透后点不到窗口，再用快捷键切回）。
也可以点标题栏的「设置」「穿透」。窗口拖动：按住标题栏拖。

### 语音识别：本地还是在线

两条路，改一行配置切换。识别接口都走 OpenAI 兼容的 `/audio/transcriptions`，
换平台只改 `provider`。

| | `backend: local`（默认） | `backend: api` |
|---|---|---|
| 音频去向 | 不出本机 | **上传到识别服务商** |
| 前置条件 | 能访问 huggingface 下模型（3GB/GPU 档，500MB/CPU 档）+ 有显卡更好 | 一个 API Key，无需显卡 |
| 单句延迟 | GPU 0.4~0.8s / CPU 1~2s | 网络 RTT + 0.3~1.0s（约 0.5~1.5s） |
| 适合 | 合规要求高、机器性能够 | 内网下不到模型、临时试用、笔记本办公机 |

在线配置（以 SiliconFlow 的 SenseVoice 为例，中文效果接近 whisper-large，无需显卡）：

```yaml
asr:
  backend: api
  api:
    provider: siliconflow     # siliconflow | openai | groq | dashscope | custom
    model: ""                 # 留空用平台默认：FunAudioLLM/SenseVoiceSmall
```

```powershell
$env:COPILOT_ASR_API_KEY = "sk-xxxx"
python run.py --check           # 会直接列出可用模型，验证 Key 与网络
```

内置 provider 默认值：`siliconflow`→SenseVoiceSmall、`openai`→whisper-1、
`groq`→whisper-large-v3-turbo、`dashscope`→paraformer-v2。自建服务用 `custom` 并填 `base_url`。

> 实测可达性（无 Key 时返回 401/403 即视为可达）：SiliconFlow、DashScope、智谱、Groq 可达；
> OpenAI 在部分网络环境下会超时。`--check` 会明确告诉你哪一个连不上。

---

## 六、开发、测试与打包

```bash
pip install -r requirements-dev.txt   # 只装测试依赖，不含 ASR
python -m pytest -q                   # 65 个用例，约 10 秒
ruff check .                          # 静态检查
```

测试刻意**不依赖声卡、GPU、网络与大模型**——用合成信号与替身对象，所以在 CI 上稳定可跑。
覆盖：配置容错、话术库解析与命中判定、重采样精度、VAD 切句、编排与降级、过期丢弃、导出。

打包 Windows 免安装版：

```bash
pip install pyinstaller==6.11.1
pyinstaller packaging/realtime-copilot.spec --noconfirm
# 产物：dist/AgentCopilot/AgentCopilot.exe（one-folder，需补 config.example.yaml 与 data/kb）
```

发布：打 tag 后由 GitHub Actions 自动打包并建 Release。

```bash
git tag v0.1.0 && git push origin v0.1.0
```

细节见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)；
线程模型与设计取舍见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)；
版本变更见 [`CHANGELOG.md`](CHANGELOG.md)。

---

## 七、已知限制

1. **Loopback 抓的是整个渲染端点**。会议软件、音乐播放器、系统提示音都会被转写。
   请让坐席把通话音频走耳机通道，并在通话时静音其他音源。
2. **必须用耳机，不能用外放**。外放会让麦克风把客户声音一起收进来，同一句被转写两次，
   还会污染检索。代码里没有做回声消除（AEC）。
3. **tkinter 只能整窗半透明**。无法做到「背景半透明、文字不透明」，已用深色高对比主题补偿。
   若必须分区透明或富文本排版，只能换 PyQt6（同时要放弃 `root.after` 的刷新机制）。
4. **VAD 在强噪声下会误切**。工厂/外呼中心等环境建议把 `vad_aggressiveness` 调到 3、
   `hangover_ms` 调到 700。
5. **CPU 档识别质量明显下降**。中文通话场景建议 8GB 以上显存的 NVIDIA 卡跑 `large-v3`；
   GPU 需要 CUDA 12 + cuDNN 9 运行库（缺 DLL 时程序会自动回退 CPU，不会崩）。
6. **大模型输出未经事实校验**。它是「参考话术」，不是合规审核过的标准答复；
   涉及金额、时效、政策的承诺，坐席必须自行核对。

---

## 八、合规与数据边界

- 通话录音、转写涉及**《个人信息保护法》的告知同意义务**，使用方需自行取得通话对方授权。
  本项目只提供技术能力，不承担合规责任。
- 程序**默认不落盘原始音频**，只保存文本转写（`sessions/` 下的 JSONL/SRT/Markdown）。
- **`asr.backend: api` 会把每一句客户语音上传到识别服务商**（`llm.provider` 则是把文本发出去）。
  这两个开关共同决定了数据边界：

  | 配置 | 客户语音 | 对话文本 | 适用 |
  |---|---|---|---|
  | `asr: local` + `llm: ollama` | 不出机 | 不出机 | 强合规（金融、医疗） |
  | `asr: local` + `llm: 云端` | 不出机 | 出网 | 常见折中 |
  | `asr: api` + 任意 | 出网 | 出网 | 仅演示或已获授权的场景 |

  数据不能出内网时，必须同时选 `local` 与 `ollama`（或自建 vLLM）。

---

## 九、排障

| 现象 | 原因与处理 |
|---|---|
| `pip install` 报 `from versions: none` 且无任何重试日志 | pip 自身网络层问题（离线环境常见），不是包不存在。换 pip 24.x，或手动指定 `--index-url` |
| 首启卡在"加载语音识别模型" | 正在下载模型（GPU 档约 3GB）。国内网络访问 huggingface.co 常失败：① 设 `HF_ENDPOINT=https://hf-mirror.com` 后重启；② 用能联网的机器预下载后把目录拷进 `models/`；③ 直接改 `asr.backend: api` 走在线识别，无需模型 |
| 在线识别报 401/403 | `COPILOT_ASR_API_KEY` 未设置或无效；`run.py --check` 会指出具体是哪个环境变量 |
| `--list-devices` 里没有 LOOPBACK | 系统无可用播放设备；或 Python 版本与 PyAudioWPatch 轮子不匹配（用 3.10~3.12） |
| 启动报「未找到 WASAPI Loopback」 | 同上；确认扬声器/耳机已连接且未禁用 |
| 有对话流但没有推荐话术 | 话术库为空 → 检查 `data/kb/`；或 `llm` 未配置且未命中 |
| 状态栏「丢帧」快速上涨 | CPU 跑不动 ASR → 换 `small`/`int8`，或降低 `max_utterance_ms` |
| 客户声音被识别成两遍 | 坐席用了外放，改耳机（本程序无回声消除） |
| 大模型一直超时 | `llm.timeout_s` 调大，或换更快的模型；网络受限时改 `ollama` |
| 关闭后进程残留 | 点标题栏 ✕（走优雅退出）；任务管理器强杀会丢未导出的会话 |

自检命令：`python -m app.main --check`（依赖 / CUDA / 设备 / 话术库 / 大模型连通性）。
无界面调试：`python -m app.main --no-ui`，转写结果直接打控制台。
