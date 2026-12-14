# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置（one-folder）。

为什么选 one-folder 而不是单文件：
- 单文件每次启动都要把上百 MB 解压到临时目录，首启 5~15 秒，坐席会以为程序没用；
- ctranslate2 / onnxruntime 的 DLL 在单文件模式下偶发加载失败；
- one-folder 便于把 models/ 放在 exe 同级，模型可复用、可手动替换。

用法：
    pyinstaller packaging/realtime-copilot.spec --noconfirm
产物：
    dist/AgentCopilot/AgentCopilot.exe
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH 由 PyInstaller 注入

datas = []
# jieba 的词典是运行时读取的数据文件，不收集会在打包后报 "dict.txt not found"
datas += collect_data_files("jieba")

hiddenimports = [
    "pyaudiowpatch",
    "webrtcvad",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "av",
    "openai",
]
hiddenimports += collect_submodules("faster_whisper.transcribe")

# 体积与冲突控制：这些包在本项目里要么用不到，要么会拖进整套科学计算栈
excludes = [
    "torch", "sentence_transformers", "transformers", "datasets",
    "matplotlib", "scipy", "pandas", "notebook", "IPython", "jupyter",
    "PyQt5", "PySide2", "PySide6", "test", "unittest",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "run.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AgentCopilot",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,           # UPX 压缩过的 ctranslate2 DLL 有崩溃报告，不用
    console=False,       # GUI 程序，不弹黑框
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AgentCopilot",
)
