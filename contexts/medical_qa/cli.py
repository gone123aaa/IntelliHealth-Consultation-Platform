"""`python -m contexts.medical_qa.cli` 的入口垫片。

职责：
- 把模块执行转发到 interfaces.cli.main，保持命令行用法稳定。
"""

from contexts.medical_qa.interfaces.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
