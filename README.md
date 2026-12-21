# 魔方成果复现包

本仓库收录最终成果所需的源码、模型权重、运行脚本和验收证据。克隆本仓库即可开始，无需再克隆上游仓库。`bimanual-rubik/` 基于上游提交 `98500199e822741975fb651f665134b12f2b8260`；`rob-twophase/` 基于 `d245031257d52b2663c5790c5410ef30aefd775f`。各目录内保留原始许可。

## 双手仿真求解（最终演示 seed 62）

需要 Linux、Python 3.12、ffmpeg。进入 `bimanual-rubik`，执行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-article.txt
.venv/bin/python -m pip install -e .
bash run_local.sh solve --seed 62 --length 20 --out runs/seed62
bash run_local.sh render runs/seed62/solve.pkl --speed 8
```

MuJoCo 版本须为 3.14.0，依赖版本见 `requirements-article.txt` 和 `uv.lock`。已训练权重位于 `bimanual-rubik/src/bimanual_rubik/policies/`。最终运行证据、录像和截图位于 `evidence/`。`solve.pkl` 仅加载自己生成或可信来源的文件。

## 两阶段求解器独立核验

需要 C++ 编译器、make、Python 3。进入 `rob-twophase`，执行：

```bash
make clean
make -j4 CPPFLAGS="-std=c++11 -lpthread -O3 -DAX -DQT"
python3 run_local.py
```

首次运行生成约 1.2 GB 查找表，后续复用。该表是可再生缓存，因此未纳入 Git。已完成的 101 项独立核验结果位于 `evidence/rob-clean-first-run-101.json`。

无需训练。最终演示录像 `evidence/showcase/bimanual_seed62_16x.mp4` 可以直接查看；重新运行可能因机器与物理仿真差异出现不同结果。原始文章见仓库内 `知乎文章_开源魔方复跑.md`。
