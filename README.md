# rl-training-status

Blender 场景 RL 多步训练（GRPO, G=4）状态页，仿 [itercad-training-status](https://brain-labbb.github.io/itercad-training-status/) 形式。

- **页面**: https://brain-labbb.github.io/rl-training-status/
- **数据**: `data.json`，由 `update_status.py` SSH 只读探测 server90 生成并推送（GitHub Pages 自动重建）
- **手动刷新**: `python3 update_status.py`（在本目录执行；探测 → 写 data.json → commit/push）
- **定时刷新（可选）**: `crontab -e` 加 `*/10 * * * * cd /Users/brain/Documents/ChatGPT/ppu/rl-training-status && /usr/bin/python3 update_status.py >> probe.log 2>&1`

## 展示内容
1. **Reward 曲线（主角）**：mean_reward vs step，阴影为 G=4 组内 min–max。数据源 `server90:/workspace/rl_ppu/rlrun/metrics.jsonl`（`{"step","scene","rewards[4],"mean_reward","n","ckpt","ts"}`）；metrics 缺失时由 rollout 分组均值兜底。
2. **每步 G=4 轨迹明细 + E/I/G 分项**：`server90:/workspace/rl_ppu/rollout/<scene>-st<step>-g<idx>.reward.json`（E 执行重放 / I 图像相似 / G 几何），含 gate=exec 失败标记与 geom（物体数/悬浮/碰撞）。
3. **训练状态**：state（running / starting / waiting / stopped）、当前步数、run_rl.sh / rollout.py / grpo.py 进程、最新 ckpt、运行日志 tail。
4. **PPU 卡 0-7（RL 区）+ 8-15（其他任务）**：`/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi` 实测（server90 是 PPU，不是 NVIDIA），含每卡进程表。
5. **Checkpoint 列表**（`rlrun/ckpt-step*.safetensors`，另列 smoke 遗留 `train/grpo-*.safetensors`）与 `/workspace` 磁盘余量。

## 约束
- 只读 server90（`/workspace/lizhiheng` 只读），远端命令仅 `python3 -` 从 stdin 执行采集脚本，绝不写远端。
- GitHub token 嵌在 git remote 中，任何输出/日志/提交信息均经脱敏，不打印明文。

## 手动启用 GitHub Pages（若 API 启用失败）
repo → Settings → Pages → Build and deployment → Source: **Deploy from a branch**，Branch: **main** / **/(root)** → Save。约 1 分钟后访问 https://brain-labbb.github.io/rl-training-status/ 。

## 文件
- `index.html` — 纯静态仪表盘（内联 SVG 绘图，无外部 CDN 依赖），每 60s 拉取 data.json
- `update_status.py` — SSH 只读采集 → data.json → git push
- `data.json` — 最近一次采集数据
