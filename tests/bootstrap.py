"""测试共用工具：把 src 注入 sys.path，使 -I 下也能导入 capreplay。"""

import os
import sys

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
