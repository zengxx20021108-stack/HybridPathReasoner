# 1 分钟运行视频 DEMO 录屏脚本

> 课程要求：录制不超过 1 分钟的项目运行视频，代码上传 GitHub 并在论文中给出链接。
> 以下步骤按时间轴排列，照着操作一遍即可录完；全程无需联网或 GPU。

## 录屏前准备（不计时）

```bash
cd HybridPathReasoner
python scripts/run_all.py        # 生成 results/ 下的真实实验数据
python src/server.py             # 保持服务运行，浏览器打开 http://127.0.0.1:8000
```

浏览器缩放到 100%，建议录制窗口 1280×720，开启系统录屏（Windows：`Win + G` 或 `Win + Alt + R`）。

## 时间轴（合计约 55 秒）

| 时间 | 画面 / 操作 | 口播要点 |
| --- | --- | --- |
| 0–8s | 终端执行 `python scripts/run_all.py`，停留显示输出 | 「一键复现：982 实体、5700 条边，452 条测试样本，基线、消融、完整框架共 10 组实验，约 13 秒跑完」 |
| 8–18s | 打开 `results/main_results.csv` 或页面底部主结果表 | 「经典基线在证据缺失样本上幻觉率 100%，完整框架降到 32.41%，可靠准确率从 34.96% 提升到 46.90%」 |
| 18–35s | 页面选择「可解样本」，点「运行推理」 | 「A\* 生成候选路径，MCTS 复核重排，展示推理路径、置信度、支持证据与困难负例」 |
| 35–48s | 切换「证据缺失样本」，再点「运行推理」 | 「关键能力：抽掉关键边后对比证据不足，系统主动拒答，抑制幻觉」 |
| 48–55s | 切到终端 / 仓库根目录，展示 README 与目录结构 | 「代码、结果、图表均在 GitHub 仓库，论文中给出链接」 |

## 备选口播（如果视频需要英文字幕）

"HybridPathReasoner combines A-star search, Monte Carlo tree search, genetic weight optimization and pluggable semantic guidance for multi-hop knowledge graph reasoning. Few-shot feature calibration and contrastive evidence retrieval let the system abstain instead of hallucinating when evidence is missing."

## 注意

- 视频中出现的学号、姓名等个人信息请自行处理；本仓库不含任何个人信息。
- 若端口 8000 被占用：`HPR_PORT=8080 python src/server.py`（Git Bash 下用 `HPR_PORT=8080 python src/server.py`）。
