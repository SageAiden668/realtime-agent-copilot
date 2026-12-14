"""控制台/打包入口。

存在的理由：PyInstaller 需要一个明确的可执行入口脚本，
而 `python -m app.main` 的模块入口不适合直接作为打包目标。

用法：
    python run.py                 图形界面
    python run.py --check         环境自检
    python run.py --list-devices  查看设备
    python run.py --no-ui         无界面调试
"""

from __future__ import annotations

import sys

from app.main import main

if __name__ == "__main__":
    sys.exit(main())
