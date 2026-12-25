#!/usr/bin/env python3
"""探测 server90 上 Blender RL 多步训练状态 -> data.json -> git push（GitHub Pages 自动重建）。

用法: python3 update_status.py
只读探测：ppu-smi / rlrun/metrics.jsonl / rollout/*.reward.json / 进程 / ckpt / 磁盘。
绝不修改 server90 任何文件（/workspace/lizhiheng 只读）。token 不会出现在任何输出里。
"""
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))  # Asia/Shanghai（仅用于本地展示/提交信息）
HOST = "server90"

# 在 server90 上以 `python3 -` 从 stdin 执行（远端 cmdline 不含脚本内容，避免 pgrep 自匹配）
COLLECTOR = r'''
import json, os, re, subprocess, time
from pathlib import Path

ROOT = Path("/workspace/rl_ppu")
RLRUN = ROOT / "rlrun_v4"
PPU_SMI = "/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"

def sh(cmd, timeout=40):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""

out = {"host_time": time.time()}

# ---- PPU 卡（ppu-smi，非 nvidia-smi）----
smi = sh(PPU_SMI)
gpus, cur = [], None
for ln in smi.splitlines():
    m = re.match(r"^\|\s+(\d+)\s+PPU", ln)
    if m:
        cur = {"i": int(m.group(1)), "mem": 0, "total": 0, "util": 0,
               "temp": None, "pwr": None, "procs": []}
        gpus.append(cur)
        continue
    if cur is not None:
        mm = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", ln)
        if mm:
            cur["mem"], cur["total"] = int(mm.group(1)), int(mm.group(2))
        mu = re.search(r"(\d+)%", ln)
        if mu:
            cur["util"] = int(mu.group(1))
        mt = re.search(r"\s(\d+)C\s", ln)
        if mt:
            cur["temp"] = int(mt.group(1))
        mp = re.search(r"(\d+)W\s*/\s*(\d+)W", ln)
        if mp:
            cur["pwr"] = int(mp.group(1))
        if ln.startswith("+---"):
            cur = None
for ln in smi.splitlines():
    m = re.match(r"^\|\s+(\d+)\s+N/A\s+N/A\s+(\d+)\s+(\S+)\s+(.+?)\s+(\d+)MiB\s*\|", ln)
    if m:
        for g in gpus:
            if g["i"] == int(m.group(1)):
                g["procs"].append({"pid": int(m.group(2)), "name": m.group(4).strip()[:60],
                                   "mem": int(m.group(5))})
out["gpus"] = gpus
out["ppu_smi_ok"] = bool(gpus)

# ---- RL 进程（run_rl.sh / rollout.py / grpo.py）----
procs = []
for p in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        argv = [a.decode(errors="replace") for a in p.read_bytes().split(b"\0") if a]
        if not argv:
            continue
        joined = " ".join(argv)
        pid = p.parent.name
        if int(pid) == os.getpid():
            continue
        kind = None
        if re.search(r"run_rl(_v\d+)?\.sh", joined):
            kind = "run_rl"
        else:
            base = [a.rsplit("/", 1)[-1] for a in argv]
            hit = next((b for b in base if b in ("grpo.py","grpo_v2.py") or re.match(r"rollout(_v\d+)?\.py$", b)), None)
            if hit:
                try:
                    cwd = os.readlink("/proc/%s/cwd" % pid)
                except Exception:
                    cwd = ""
                if "rl_ppu" in joined or cwd.startswith(str(ROOT)):
                    kind = hit[:-3]
        if kind:
            et = sh("ps -p %s -o etimes=" % pid).strip()
            procs.append({"pid": int(pid), "kind": kind,
                          "elapsed_s": int(et) if et.isdigit() else None,
                          "cmd": joined[:200]})
    except Exception:
        pass
out["procs"] = procs
out["training_running"] = bool(procs)

# ---- metrics.jsonl 聚合续训链 v2->v3->v4 成连续曲线 ----
RUN_CHAIN = ["rlrun_v2", "rlrun_v3", "rlrun_v4"]
points = []; gstep = 0
for _run in RUN_CHAIN:
    _mp = ROOT / _run / "metrics.jsonl"
    if not _mp.exists():
        continue
    for line in _mp.read_text(errors="replace").splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if not isinstance(d, dict) or "step" not in d or "mean_reward" not in d:
            continue
        try:
            _local = int(d["step"]); _mr = float(d["mean_reward"]); _rw = [float(x) for x in (d.get("rewards") or [])]
        except Exception:
            continue
        gstep += 1
        points.append({"step": gstep, "local_step": _local, "run": _run,
                       "mean_reward": _mr, "rewards": _rw, "n": d.get("n", len(_rw)), "ts": d.get("ts")})
metrics_path = RLRUN / "metrics.jsonl"
out["metrics_path"] = str(metrics_path)
out["metrics_exists"] = metrics_path.exists()
out["metrics_lines"] = len(points)
out["run_chain"] = RUN_CHAIN

# ---- rollout reward 明细（G=4 分组 + smoke 单次）----
rolls = []
try:
    files = sorted(ROOT.glob("rollout/*.reward.json"),
                   key=lambda f: f.stat().st_mtime, reverse=True)[:240]
except Exception:
    files = []
for f in files:
    try:
        d = json.loads(f.read_text(errors="replace")[:200000])
        st = f.stat()
    except Exception:
        continue
    name = f.name[:-len(".reward.json")]
    m = re.match(r"^(.*)-(st\d+-g\d+)$", name)
    if m:
        scene, tag = m.group(1), m.group(2)
    else:
        parts = name.split("-", 1)
        scene, tag = parts[0], (parts[1] if len(parts) > 1 else "")
    info = d.get("info") or {}
    geom = d.get("geom") or {}
    rolls.append({"scene": scene, "tag": tag, "file": f.name, "mtime": st.st_mtime,
                  "reward": d.get("reward"), "E": d.get("E"), "I": d.get("I"), "G": d.get("G"),
                  "gate": d.get("gate"), "replay_rc": info.get("replay_rc"),
                  "err": (str(info.get("err", ""))[:160] or None),
                  "n_mesh": geom.get("n_mesh"), "floating": geom.get("floating"),
                  "collision": geom.get("collision")})
groups = {}
for r in rolls:
    m = re.match(r"^st(\d+)-g(\d+)$", r["tag"] or "")
    if not m:
        continue
    key = (int(m.group(1)), r["scene"])
    g = groups.setdefault(key, {"step": key[0], "scene": key[1], "trajs": {}})
    g["trajs"][int(m.group(2))] = r
glist = []
for (step, scene), g in sorted(groups.items()):
    n = max(g["trajs"]) + 1
    tr = [g["trajs"].get(i) for i in range(n)]
    vals = [t["reward"] for t in tr if t and t.get("reward") is not None]
    mean = sum(vals) / len(vals) if vals else None
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 if vals else None
    glist.append({"step": step, "scene": scene, "trajs": tr, "mean": mean, "std": std,
                  "mtime": max(t["mtime"] for t in tr if t)})
out["rollout_groups"] = glist[-60:]
out["rollout_singles"] = [r for r in rolls
                          if not re.match(r"^st\d+-g\d+$", r["tag"] or "")][:10]
out["rollout_total"] = len(list(ROOT.glob("rollout/*.reward.json")))

# ---- checkpoints ----
cks = []
for base, pat, src in ((RLRUN, "ckpt-step*.safetensors", "rlrun"),
                       (RLRUN, "*.safetensors", "rlrun"),
                       (ROOT / "train", "grpo-*.safetensors", "smoke")):
    try:
        for f in base.glob(pat):
            if any(c["path"] == str(f) for c in cks):
                continue
            st = f.stat()
            m = re.search(r"step(\d+)", f.name)
            cks.append({"name": f.name, "path": str(f), "size_mb": round(st.st_size / 1e6, 1),
                        "mtime": st.st_mtime, "step": int(m.group(1)) if m else None, "src": src})
    except Exception:
        pass
cks.sort(key=lambda c: c["mtime"])
out["checkpoints"] = cks

# ---- 运行配置（best effort）与日志 ----
cfg = {}
for cand in (RLRUN / "run_rl.sh", ROOT / "rollout" / "run_rl.sh", ROOT / "run_rl.sh"):
    if cand.exists():
        txt = cand.read_text(errors="replace")[:20000]
        cfg["path"] = str(cand)
        for k, pat in (("total_steps", r"(?:TOTAL_STEPS|N_STEPS|NSTEPS|STEPS)\s*=\s*(\d+)"),
                       ("scenes", r"SCENES\s*=\s*\(([^)]*)\)"),
                       ("turns", r"TURNS\s*=\s*(\d+)"),
                       ("group_size", r"(?:GROUP_SIZE|G)\s*=\s*(\d+)")):
            m = re.search(pat, txt)
            if m:
                cfg[k] = m.group(1).strip()
        break
# 运行中的 launcher 命令行是权威配置：run_rl.sh <nsteps> <scene>
for pr in procs:
    m = re.search(r"run_rl(?:_v\d+)?\.sh\s+(\d+)\s+(\S+)", pr["cmd"])
    if m:
        cfg["total_steps"], cfg["scenes"] = m.group(1), m.group(2)
    m2 = re.search(r"rollout(?:_v\d+)?\.py\s+\S+\s+\S+\s+\d+\s+(\d+)\s+(\d+)", pr["cmd"])
    if m2:
        cfg["turns"], cfg["limit"] = m2.group(1), m2.group(2)
if "total_steps" not in cfg and "path" in cfg:
    txt = Path(cfg["path"]).read_text(errors="replace")[:20000]
    m = re.search(r"NSTEPS=\$\{1:-(\d+)\}", txt)
    if m:
        cfg["total_steps"] = m.group(1)
    m = re.search(r"SCENE=\$\{2:-(\S+?)\}", txt)
    if m:
        cfg["scenes"] = m.group(1)
out["run_cfg"] = cfg
logp = ROOT / "logs" / "rl_run.log"
if not logp.exists():
    logs = sorted((ROOT / "logs").glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True)
    logp = logs[0] if logs else None
if logp and logp.exists():
    raw = logp.read_text(errors="replace")[-4000:]
    raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    st = logp.stat()
    out["run_log"] = {"path": str(logp), "size": st.st_size, "mtime": st.st_mtime,
                      "tail": "\n".join(raw.splitlines()[-14:])}

# ---- 当前步 rollout 进度 + GRPO 日志 ----
try:
    rlogs = list(RLRUN.glob("rollout_*_*.log"))
    def sidx(f):
        m = re.match(r"rollout_(\d+)_(\d+)\.log$", f.name)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    if rlogs:
        mx = max(sidx(f)[0] for f in rlogs)
        lines = []
        for f in sorted(rlogs, key=sidx):
            if sidx(f)[0] != mx:
                continue
            tl = [l for l in f.read_text(errors="replace")[-3000:].splitlines() if l.strip()]
            turn = next((l for l in reversed(tl) if l.startswith("turn ")), tl[-1] if tl else "")
            lines.append({"g": sidx(f)[1], "line": turn[:140], "mtime": f.stat().st_mtime})
        out["step_progress"] = {"step": mx, "lines": lines}
except Exception:
    pass
gp = RLRUN / "grpo.log"
if gp.exists():
    raw = re.sub(r"\x1b\[[0-9;]*m", "", gp.read_text(errors="replace")[-2500:])
    out["grpo_log"] = {"path": str(gp), "mtime": gp.stat().st_mtime,
                       "tail": "\n".join(raw.splitlines()[-8:])}

# ---- 磁盘 / 状态机 / runs ----
try:
    st = os.statvfs("/workspace")
    out["disk_free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 1)
except Exception:
    pass
latest = points[-1] if points else None
out["latest"] = latest
if procs:
    out["state"] = "running" if points else "starting"
elif points:
    out["state"] = "stopped"
else:
    out["state"] = "waiting"
runs = []
if points or RLRUN.exists():
    runs.append({"name": "rlrun", "path": str(RLRUN), "points": points[-5000:],
                 "latest": latest, "active": bool(procs),
                 "checkpoints": [c["name"] for c in cks if c["src"] == "rlrun"]})
out["runs"] = runs

print(json.dumps(out, ensure_ascii=False))
'''


def git(*args):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, env=env)


def scrub(s):
    """任何 git 输出先脱敏，绝不泄露 remote 里嵌的 token。"""
    return re.sub(r"https://[^@\s]+@", "https://***@", s or "")


def main():
    now = datetime.now(TZ)
    stamp = now.isoformat(timespec="seconds")
    prev = {}
    try:
        prev = json.loads((REPO / "data.json").read_text())
    except Exception:
        pass
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST, "python3 -"],
            input=COLLECTOR, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout)[-400:])
        remote = json.loads(r.stdout)
        data = {"updated_at": stamp, "ssh_ok": True, **remote}
    except Exception as e:
        data = dict(prev)
        data.update({"updated_at": stamp, "ssh_ok": False, "error": str(e)[:300]})

    (REPO / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    latest = data.get("latest") or {}
    gpus = data.get("gpus") or []
    rl_gpus = [g for g in gpus if g["i"] <= 7]
    free = sum(1 for g in rl_gpus if g["util"] < 10 and g["mem"] < 2000)
    state = data.get("state", "?")
    summary = (f"ssh={'OK' if data.get('ssh_ok') else 'FAIL'} state={state} "
               f"step={latest.get('step', '-')} reward={latest.get('mean_reward', '-')} "
               f"groups={len(data.get('rollout_groups') or [])} "
               f"freePPU={free}/{len(rl_gpus)} ckpt={len(data.get('checkpoints') or [])} "
               f"disk={data.get('disk_free_gb', '?')}GB")

    git("add", "data.json")
    pushed = "no-change"
    if git("status", "--porcelain").stdout.strip():
        git("commit", "-m", f"probe {now:%m-%d %H:%M} | {summary}")
        if git("remote").stdout.strip():
            p = git("push", "origin", "main")
            pushed = "pushed" if p.returncode == 0 else "PUSH_FAIL"
            if p.returncode != 0:
                print("PUSH_FAIL:", scrub((p.stderr or "")[-300:]))
        else:
            pushed = "no-remote"
    print(f"[{stamp}] {summary} git={pushed}")
    if not data.get("ssh_ok"):
        print("SSH_ERROR:", data.get("error", ""))


if __name__ == "__main__":
    main()
