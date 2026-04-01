# -*- coding: utf-8 -*-
"""兼容入口：保留原来的 train_gnn.py 运行方式。

用法：
  python train_gnn.py [args...]
等价于：
  python step0_cli.py [args...]
"""
from step0_cli import main_cli

if __name__ == "__main__":
    main_cli()
