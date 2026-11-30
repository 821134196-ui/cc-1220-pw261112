#!/usr/bin/env python3
"""capreplay 命令行入口（隔离模式安全）。

Python 3.11 的 -I 隐含 -P：脚本目录与 PYTHONPATH 都不会进入 sys.path。
因此本入口先把自身目录注入 sys.path，再用 runpy 以 __main__ 方式运行
capreplay.cli，保证整个加载过程都在 -I 下完成，数据目录中的同名模块
（如伪造的 json.py）不会被误导入。

用法：
    python3 -I run.py generate --data-dir ../data
    python3 -I run.py replay   --data-dir ../data --out ../out
"""

import os
import runpy
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if __name__ == "__main__":
    runpy.run_module("capreplay.cli", run_name="__main__", alter_sys=True)
