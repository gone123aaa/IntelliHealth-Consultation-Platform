"""支持 `python -m rag_eval` 运行命令行。"""

from __future__ import annotations

import sys

from rag_eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
