# 变更记录

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本。

## [Unreleased]

### 新增

- **在线语音识别后端**（`asr.backend: api`）：走 OpenAI 兼容 `/audio/transcriptions`，
  解决「内网下不到 huggingface 模型」的硬阻塞。内置 siliconflow / openai / groq / dashscope
  四家默认端点与模型，`custom` 可指向自建服务。
  - 自动把 16k/16bit/mono 裸 PCM 封装为标准 WAV 再上传
  - 部分平台不接受 `language` 参数（如 SenseVoice 自带语种判定），首次被拒后自动省略并记住
  - `--check` 直接列出该 Key 下可用模型，不产生识别费用
  - 失败安全返回空串，不抛异常打断流水线；README 合规章节新增数据边界对照表
- ASR 引擎改为工厂 + Protocol（`app/asr/base.py`），本地与在线实现共用同一接口

### 测试

- 新增 `tests/test_asr_api.py`（17 个用例）：WAV 容器头正确性、provider 默认值解析、
  参数拒绝后的降级只发生一次、网络异常安全返回、配置非法值回退
- 新增 `tests/test_cli.py`（4 个用例，走真实子进程）：退出码、非 UTF-8 控制台下的输出、
  缺依赖时的降级提示
- 全量 86 个用例通过

### 修复

- **Windows 下命令输出中文崩溃**：`--list-devices` 在输出被重定向（管道/日志/CI）时，
  Python 默认用 ANSI 代码页，打印中文抛 `UnicodeEncodeError`，进程退出码 1。
  已在入口强制 `stdout/stderr` 为 UTF-8 + `errors="replace"`。
  这是 GitHub Actions 的 Windows runner 上真实触发过的失败。

## [0.1.0] - 2026-12-14

首个可运行版本：WASAPI 双路采集 → 本地 ASR → 混合检索 → 置顶悬浮窗全链路打通。

### 新增

- **双路采集**：`pyaudiowpatch` 抓 WASAPI Loopback（客户声）+ 麦克风（客服声），
  不依赖虚拟声卡；格式按 float32/int16 × 声道数逐个降级尝试，换设备不会启动失败。
- **说话人区分**：以采集设备分轨，不做声纹分离，零误判。
- **端点检测**：webrtcvad 30ms 帧 + 300ms 预卷 + 500ms 尾静音 + 8~12s 强制切分；
  webrtcvad 缺失时退化为自适应噪声底的能量 VAD。
- **本地转写**：faster-whisper 封装，运行时探测 CUDA；有卡加载失败（缺 cuDNN）自动回退 CPU。
- **知识库**：支持 md / txt / csv / json 四种格式；自研 BM25（倒排索引）+ 可选 BGE 向量，
  RRF 排序；无 sentence-transformers 时自动退化为纯 BM25。
- **命中判定**：置信度 = 覆盖率 0.65 + 分数饱和 0.35；`hit` 需同时满足阈值与 top1/top2 间隔。
- **大模型**：单一 OpenAI 兼容客户端，provider 可切 deepseek/qwen/openai/ollama/custom；
  超时 8s、单次重试、并发 1、节流 2s、过期结果丢弃；失败降级为知识库片段。
- **情绪**：文本规则（负面词加权）+ 声学特征（响度/过零率/基频抖动）融合，
  非对称平滑（升快降慢）。
- **悬浮窗**：无边框置顶半透明，拖拽 / 折叠 / 鼠标穿透 / 全局热键；对话流双色着色 + 时间戳。
- **会话导出**：JSONL / SRT / Markdown 三种格式，默认不落盘原始音频。
- **自检命令**：`--check` 按「必须 / 降级 / 可选」三级判定，无 GPU、无 Key 不再误报为致命错误。

### 修复

- **线程方法名与框架属性冲突**：`RecommendationWorker._handle` 与 Python 3.13
  `threading.Thread._handle` 冲突，线程启动后被覆盖，导致 `'_ThreadHandle' object is not callable`，
  且异常发生在工作线程内、主流程表面正常。重命名为 `_on_segment`。
- **BM25 分数不可作跨库阈值**：原始分数受文档长度与词频饱和影响，改为覆盖率主导的置信度。
- **命中判定的"高分例外"导致歧义误判**：「投诉」等单词查询两条话术分差 0.01 仍被判命中，
  坐席会拿到半对话术。删除例外分支。
- **会话记录持有 PCM**：`SessionRecorder` 直接存 `TranscriptSegment`，一句最长 12s（约 380KB），
  长通话会耗尽内存。改为入库前剥离 `pcm`。
- **LLM 线程阻塞进程退出**：HTTP 卡到超时会让进程无法退出，改为 daemon 线程。
- **切设备后残留旧任务**：切换音频设备时未清空队列，会补上屏上一台设备采到的句子。
- **情绪平滑过慢**：对称 EMA 让一句明显怒吼只推到"不满"，改为非对称（升 0.35 / 降 0.75）。

### 已知限制

- 无回声消除：坐席外放会导致客户声被麦克风二次采集。
- 按句输出，无逐字实时上屏。
- tkinter 整窗 alpha，无法做到"背景半透明、文字不透明"。
- 首次启动需联网下载 ASR 模型；国内网络可设 `HF_ENDPOINT=https://hf-mirror.com`。
