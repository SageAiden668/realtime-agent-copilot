# 架构说明

面向维护者。使用者请先读根目录 [`README.md`](../README.md)。

## 1. 设计约束（先看这个，后面的取舍都从这里推导）

| 约束 | 来源 | 对设计的强制影响 |
|---|---|---|
| 不能装虚拟声卡 | 需求 | 必须用 WASAPI Loopback 抓渲染端点，客户声只能"旁路"获取 |
| 说话人必须可分 | 需求 | 不做声纹分离，改用"双路采集 = 天然分轨"，零误判、零延迟 |
| 实时性 | 坐席场景 | 全链路有界队列，宁可丢帧不可积压；ASR 单线程串行 |
| 本地优先 | 合规 | ASR 与检索本地跑，只有未命中才出网；音频不落盘 |
| UI 不能卡 | tkinter 单线程 | 工作线程绝不碰控件，统一走 `root.after(50)` 轮询 |
| 任何一环失败都要有输出 | 坐席不能白屏 | LLM → 知识库片段 → 静态话术 三级降级 |

## 2. 数据流

```
                    ┌─────────────── T1 PortAudio 回调 ───────────────┐
 系统渲染端点 ──WASAPI Loopback──▶ AudioChunk(48k/2ch/float32) ──▶ Q_audio_c
 麦克风       ──WASAPI 采集────▶ AudioChunk(48k/2ch/float32) ──▶ Q_audio_a
                    └────────────────────────────────────────────────┘
                                    │ 有界 50，满则丢最旧
                    ┌───────────────▼────────── T3a / T3b ───────────┐
                    │ 下混 → 抗混叠降采样 16k → webrtcvad 30ms 帧    │
                    │ preroll 300ms / hangover 500ms / 8~12s 强制切分 │
                    └───────────────┬────────────────────────────────┘
                                    │ Utterance(pcm, t_start, t_end, speaker)
                    ┌───────────────▼────────── T4（单线程串行）──────┐
                    │ faster-whisper → 幻觉过滤 → TranscriptSegment  │
                    └───────────────┬────────────────────────────────┘
                                    │ Q_segment
                    ┌───────────────▼────────── T5a 编排 ────────────┐
                    │ 情绪融合 · 混合检索 · 命中判定                  │
                    └──────┬──────────────────────────┬──────────────┘
                     命中   │                          │ 未命中
                    ┌───────▼────────┐      ┌──────────▼───────── T5b ──┐
                    │ 标准话术直出    │      │ 并发 1 · 节流 2s · 过期丢弃 │
                    └───────┬────────┘      └──────────┬────────────────┘
                            └──────────┬───────────────┘
                                  Q_ui │ 有界 400
                    ┌──────────────────▼─────────────────────────────┐
                    │ 主线程 root.after(50) 排空队列 → 渲染悬浮窗      │
                    └────────────────────────────────────────────────┘
```

## 3. 关键数据契约

| 结构 | 位置 | 说明 |
|---|---|---|
| `AudioChunk` | `core/models.py` | 采集回调产物，单声道 float32、**未重采样**（回调里绝不做重活） |
| `Utterance` | 同上 | 一句话，16k/16bit/mono 的 bytes，带会话相对起止时间 |
| `TranscriptSegment` | 同上 | 转写结果，含 `seq`（单调递增，用于过期判定）与 ASR 耗时 |
| `Suggestion` | 同上 | 上屏话术，`source ∈ {kb, llm, fallback}`，`for_seq` 指向对应的客户发言 |
| `RetrievalResult` | 同上 | `reason ∈ {hit, low_score, ambiguous, empty, not_ready}` |

**时间基准**：全部用 `SessionClock`（`time.monotonic()` 相对秒）。两路音频必须在同一时间基上
才能按真实先后排序；用 wall clock 会被系统校时打断。

## 4. 三个必然踩到的坑（已处理，改动时别退回去）

### 4.1 线程方法名不能叫 `_handle`

Python 3.13 的 `threading.Thread` 内部有 `_handle` 属性，线程启动后会被框架赋值覆盖。
子类里定义 `_handle` 方法会在启动瞬间失效，报 `'_ThreadHandle' object is not callable`，
而且**异常发生在工作线程里，主流程看起来一切正常**，极难定位。

→ 规则：`Thread` 子类的方法一律避开 `_handle`、`_started`、`_ident`、`_target` 等内部名。

### 4.2 BM25 原始分数不能直接当置信度

同一句话在 13 条话术的库里得 3 分、在 3000 条的库里得 12 分，都是正常的。拿绝对分数做阈值
无法跨库移植。

→ 采用「查询词覆盖率 × 0.65 + 分数饱和 × 0.35」。覆盖率是 0~1 的稳定量，阈值才有意义。

### 4.3 命中判定不能有"高分例外"

曾有一条 "分数 ≥ 阈值+0.18 就跳过 top1/top2 间隔检查" 的捷径。实测「投诉」这类单词查询会让
两条话术得分只差 0.01，该例外直接把歧义判成命中，坐席拿到只对一半的话术。

→ 规则：`hit = (top1 ≥ threshold) AND (top1 - top2 ≥ margin)`，没有例外分支。

## 5. 并发与背压

| 线程 | 数量 | 阻塞点 | 退出方式 |
|---|---|---|---|
| PortAudio 回调 | 2 | 无（只做下混+入队） | 关闭 stream |
| `SegmentationWorker` | 2 | `Q_audio.get(timeout=0.2)` | 哨兵 `None` |
| `ASRWorker` | 1 | `Q_asr.get(timeout=0.2)` + 推理 | 哨兵 |
| `RecommendationWorker` | 1 | `Q_segment.get(timeout=0.2)` | 哨兵 |
| `LLMWorker` | 1（**daemon**） | HTTP ≤ 8s | 守护线程，不阻塞进程退出 |

- 音频队列满 → 丢最旧帧。积压 3 秒的音频对坐席毫无价值，还会让建议永远晚于客户开口。
- LLM 队列满 → 丢最旧任务；结果返回时比对 `latest_customer_seq`，过期直接丢弃。
- 关闭顺序：停采集 → `stop_event.set()` → 投哨兵 → `join(2.0)`；LLM 线程设为 daemon 防止
  HTTP 卡住导致进程不退出。

## 6. 扩展点

### 换 ASR 引擎
`app/asr/base.py` 定义了 `ASREngine` 协议（`load` / `transcribe` / `ready` / `describe`）与
`create_engine` 工厂，现有两个实现：

- `engine.py` — 本地 faster-whisper
- `api_engine.py` — 在线 OpenAI 兼容 `/audio/transcriptions`

新增引擎（如 sherpa-onnx 流式）只需实现该协议并在工厂里挂一行，`ASRWorker` 与
`AppController` 均无需改动。注意协议约定 `transcribe` 返回 `(文本, 语音结束秒数)`。

### 换成 PyQt6
`ui/window.py` 与 `ui/widgets.py` 是唯一接触 tkinter 的地方，`AppController` 只通过
`ui_queue` 与它通信。替换时保留事件契约（`EV_TRANSCRIPT` / `EV_SUGGESTION` / ...）即可。

### 换成别的向量模型
`kb/index.py` 的 `_build_vectors` 与 `search_vector` 是仅有的两处耦合；
`BGE_QUERY_PREFIX` 因模型而异，换模型时一并调整。

## 7. 已知不足

- 无回声消除（AEC）：客服外放会让客户声串进麦克风，同一句被转写两次。
- 无实时增量转写：按句输出，句末才有结果，不是逐字上屏。
- 情绪是规则+声学特征，不是训练过的 SER 模型；它擅长判断"要不要提高警惕"，
  不适合做精细情绪分类。
- 知识库索引常驻内存，万级以上话术建议换向量库（FAISS/pgvector）。
