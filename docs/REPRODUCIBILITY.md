# 环境复现

目标解释器是 CPython 3.12。此计算机安装了托管的 3.12.16，基础解释器保存在项目 `.tools/python/`，虚拟环境为独立的 `.venv/`。复制代码后请重新创建虚拟环境，使用本机 Python 3.12。依赖清单为 `requirements.in`，带 SHA-256 与精确版本的安装文件为 `requirements-lock.txt`。安装器拒绝缺少已锁定轮子的组合。Windows x64 是实际验收环境。

```powershell
& .\scripts\setup_environment.ps1 -Python 'C:\Path\To\Python312\python.exe'
.\.venv\Scripts\python.exe scripts/smoke_test.py --generate-only
.\.venv\Scripts\python.exe scripts/smoke_test.py --synthetic
.\.venv\Scripts\python.exe scripts/smoke_test.py --cuda-check
.\.venv\Scripts\python.exe scripts/run_tests.py
```

Linux/macOS 迁移入口如下。先检查目标架构在上游提供锁定版本的二进制轮子，再执行完整验证。若平台的依赖标记引入新包，使用 `uv pip compile requirements.in --python-version 3.12 --universal --generate-hashes --output-file requirements-lock.txt` 重新生成并审查锁文件。CUDA 仅在兼容的 NVIDIA 驱动和 XGBoost 发行包上使用。默认走 CPU。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-lock.txt
.venv/bin/python scripts/verify_environment.py
.venv/bin/python scripts/run_tests.py
.venv/bin/python scripts/serve.py
```

`threadpoolctl` 是直接依赖，任务内约束 BLAS/OpenMP 线程。SQLite 随解释器提供。环境证据位于 `outputs/environment/`。
