#!/usr/bin/env python
"""GPU job scheduler for the A6000 node (2026-11-17, main experiment E0-T0 vs E2-T0). Replaces the per-GPU queue.sh runners.

    scripts/server/sched.sh start            # detached daemon (setsid + nohup; survives the session)
    scripts/server/sched.sh add  jobs.json   # add / update jobs (list of job dicts, see below); re-read every poll
    scripts/server/sched.sh status           # table of jobs and GPUs
    scripts/server/sched.sh stop             # stop the daemon (running jobs keep running; re-attached on the next start)

Rules (user, 2026-11-17):
  * candidate GPUs: every GPU except index 2 (faulty VRAM); all must be the same model (checked at start, A6000).
  * a GPU is free when nvidia-smi reports < 1 GiB used and no process of another user on it, at TWO consecutive polls one minute
    apart (other users' processes are invisible inside their containers, so memory is the effective test).
  * at most MAX_GPUS GPUs occupied (2 until 2026-11-23, then 4 by user request: GPUs 6/7 idle) by our jobs at any time; training jobs first; eval / probe jobs prefer the GPU of the
    training job they belong to (`affinity`) when the free memory there allows, otherwise they queue for a slot.
  * when no GPU is available, re-check (a "waiting" line is logged at most every 5 min); never touch a GPU someone else uses.
  * a failed job with `resume: true` is re-queued (the training resumes from its latest checkpoint, on any free GPU of the same
    model); after 3 failed attempts it is marked failed and left alone.
  * every assignment / completion / failure is logged with time, job, GPU and pid in <state_dir>/sched.log.

Job dict fields: id (unique), cpu (true = CPU-only job, no GPU / slot), cmd (bash, run from the repo root with .venv + .env + CUDA_VISIBLE_DEVICES), kind
("train" | "eval" | "probe" | "other"), mem_gib (estimate, default 8), affinity (train job id whose GPU may be shared),
after (list of job ids that must be done), wait_file (path that must exist first), resume (bool), success_file (optional path that
must exist for the job to count as done; also used to re-attach after a scheduler restart).
State: <state_dir>/jobs.json (definitions), state.json (status per job), <id>.<attempt>.log (job output).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
STATE_DIR = REPO / "outputs" / "server_logs" / "sched"
EXCLUDED_GPUS = {2}
MAX_GPUS = 4  # 2026-11-23 user: GPUs 6 and 7 are idle, use them too (was 2)
FREE_MIB = 1024
CONFIRM_POLLS = 2          # consecutive free polls (1 min apart) before a GPU is assignable
POLL_S = 60
WAIT_LOG_S = 300
GPU_TOTAL_MIB = 49140
MAX_ATTEMPTS = 3


def now() -> str:
    return datetime.now(timezone.utc).strftime("%F %T")


def log(msg: str) -> None:
    line = f"[{now()} UTC] {msg}"
    print(line, flush=True)
    with open(STATE_DIR / "sched.log", "a") as f:
        f.write(line + "\n")


def load_json(p: Path, default):
    try:
        return json.load(open(p))
    except Exception:
        return default


def save_json(p: Path, obj) -> None:
    tmp = p.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, p)


# ----------------------------------------------------------------------------- GPUs
def gpu_snapshot() -> Dict[int, dict]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    gpus = {}
    for line in out.strip().splitlines():
        idx, name, mem, uuid = [x.strip() for x in line.split(",")]
        gpus[int(idx)] = {"name": name, "mem": int(mem), "uuid": uuid, "foreign_procs": 0}
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    me = os.getuid()
    for line in apps.strip().splitlines():
        if not line.strip():
            continue
        uuid, pid = [x.strip() for x in line.split(",")]
        try:
            owner = os.stat(f"/proc/{pid}").st_uid
        except FileNotFoundError:
            owner = -1
        if owner != me:
            for g in gpus.values():
                if g["uuid"] == uuid:
                    g["foreign_procs"] += 1
    return gpus


# ----------------------------------------------------------------------------- scheduler
class Scheduler:
    def __init__(self):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.jobs: Dict[str, dict] = {}
        self.state: Dict[str, dict] = load_json(STATE_DIR / "state.json", {})
        self.procs: Dict[str, subprocess.Popen] = {}
        self.free_polls: Dict[int, int] = {}
        self.last_wait_log = 0.0
        self.model: Optional[str] = None

    # ---- bookkeeping
    def reload_jobs(self):
        self.jobs = {j["id"]: j for j in load_json(STATE_DIR / "jobs.json", [])}
        for jid in self.jobs:
            self.state.setdefault(jid, {"status": "pending", "attempts": 0, "gpu": None, "pid": None, "model": None, "history": []})

    def running_gpus(self) -> Dict[int, List[str]]:
        occ: Dict[int, List[str]] = {}
        for jid, st in self.state.items():
            if st["status"] == "running" and st["gpu"] is not None:
                occ.setdefault(st["gpu"], []).append(jid)
        return occ

    def deps_ok(self, j: dict) -> bool:
        for d in j.get("after", []):
            if self.state.get(d, {}).get("status") != "done":
                return False
        wf = j.get("wait_file")
        if wf and not Path(wf).exists():
            return False
        return True

    # ---- launching
    def launch(self, jid: str, gpu: int, gpus: Dict[int, dict]):
        j, st = self.jobs[jid], self.state[jid]
        st["attempts"] += 1
        logf = STATE_DIR / f"{jid}.{st['attempts']}.log"
        vis = "" if gpu is None else str(gpu)  # cpu-only jobs (cpu: true) run with no GPU and take no slot
        env_cmd = (f"cd {REPO} && source .venv/bin/activate && set -a && source .env && set +a && "
                   f"export CUDA_VISIBLE_DEVICES={vis} SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 && {j['cmd']}")
        p = subprocess.Popen(["bash", "-c", env_cmd], stdout=open(logf, "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=REPO)
        self.procs[jid] = p
        st.update({"status": "running", "gpu": gpu, "pid": p.pid, "started": now(), "log": str(logf), "model": gpus[gpu]["name"] if gpu is not None else st.get("model")})
        st["history"].append({"attempt": st["attempts"], "gpu": gpu, "started": now(), "pid": p.pid})
        log(f"ASSIGN job={jid} kind={j.get('kind', 'other')} gpu={gpu} attempt={st['attempts']} pid={p.pid} log={logf.name}")

    def reattach(self):
        """after a scheduler restart: jobs marked running whose pid is alive stay running (tracked by pid), others are closed."""
        for jid, st in self.state.items():
            if st["status"] != "running":
                continue
            pid = st.get("pid")
            alive = pid and Path(f"/proc/{pid}").exists()
            if alive:
                log(f"REATTACH job={jid} pid={pid} gpu={st['gpu']}")
            else:
                self.finish(jid, rc=None)

    def finish(self, jid: str, rc: Optional[int]):
        j, st = self.jobs.get(jid, {}), self.state[jid]
        sf = j.get("success_file")
        ok = (rc == 0) if rc is not None else True
        if sf:
            ok = ok and Path(sf).exists()  # a non-zero exit is a failure even if an intermediate success file exists (2026-11-20)
        st["history"][-1].update({"finished": now(), "rc": rc, "ok": ok}) if st["history"] else None
        st.update({"pid": None, "finished": now()})
        if ok:
            st["status"] = "done"; st["gpu"] = None
            log(f"DONE   job={jid} rc={rc}")
        elif j.get("resume") and st["attempts"] < MAX_ATTEMPTS:
            st["status"] = "pending"; st["gpu"] = None
            log(f"FAIL   job={jid} rc={rc} attempt={st['attempts']} -> re-queued (resumes from its latest checkpoint)")
        else:
            st["status"] = "failed"; st["gpu"] = None
            log(f"FAIL   job={jid} rc={rc} attempt={st['attempts']} -> failed, left alone")
        self.procs.pop(jid, None)

    def poll_procs(self):
        for jid in list(self.state):
            st = self.state[jid]
            if st["status"] != "running":
                continue
            p = self.procs.get(jid)
            if p is not None:
                rc = p.poll()
                if rc is not None:
                    self.finish(jid, rc)
            elif st.get("pid") and not Path(f"/proc/{st['pid']}").exists():
                self.finish(jid, rc=None)

    # ---- one scheduling pass
    def schedule(self):
        gpus = gpu_snapshot()
        cand = {i: g for i, g in gpus.items() if i not in EXCLUDED_GPUS}
        if self.model is None:
            names = {g["name"] for g in cand.values()}
            self.model = cand[min(cand)]["name"]
            log(f"candidate GPUs {sorted(cand)}: models {sorted(names)}" + ("" if len(names) == 1 else " — MIXED MODELS, resumes restricted to the same model"))
        occ = self.running_gpus()
        for i, g in cand.items():
            free = g["mem"] < FREE_MIB and g["foreign_procs"] == 0 and i not in occ
            self.free_polls[i] = self.free_polls.get(i, 0) + 1 if free else 0
        confirmed = [i for i in cand if self.free_polls.get(i, 0) >= CONFIRM_POLLS]
        pending = [j for j in self.jobs.values() if self.state[j["id"]]["status"] == "pending" and self.deps_ok(j)]
        pending.sort(key=lambda j: (0 if j.get("kind") == "train" else 1))
        waited = False
        for j in pending:
            jid, st = j["id"], self.state[j["id"]]
            occ = self.running_gpus()
            need_model = st.get("model") or self.model
            if j.get("cpu"):  # (0) cpu-only job: no GPU, no slot
                self.launch(jid, None, gpus); continue
            # (1) share the GPU of the training job this job belongs to
            aff = j.get("affinity")
            if aff and self.state.get(aff, {}).get("status") == "running":
                g = self.state[aff]["gpu"]
                if g is not None and gpus[g]["mem"] + j.get("mem_gib", 8) * 1024 <= GPU_TOTAL_MIB - 1024 and gpus[g]["name"] == need_model:
                    self.launch(jid, g, gpus); gpus[g]["mem"] += j.get("mem_gib", 8) * 1024; continue
            # (2) a free, confirmed GPU within the slot limit
            if len(occ) < MAX_GPUS:
                free = [i for i in confirmed if i not in occ and gpus[i]["name"] == need_model]
                if free:
                    g = free[0]; self.launch(jid, g, gpus); self.free_polls[g] = 0; continue
            waited = True
        if waited and time.time() - self.last_wait_log > WAIT_LOG_S:
            self.last_wait_log = time.time()
            log(f"WAIT   pending={[j['id'] for j in pending if self.state[j['id']]['status'] == 'pending']} occupied={sorted(self.running_gpus())} "
                f"confirmed_free={confirmed} mem={ {i: g['mem'] for i, g in cand.items()} }")

    def run(self):
        log(f"scheduler start pid={os.getpid()} max_gpus={MAX_GPUS} excluded={sorted(EXCLUDED_GPUS)}")
        self.reload_jobs(); self.reattach()
        stop = {"flag": False}
        signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
        while not stop["flag"]:
            self.reload_jobs(); self.poll_procs(); self.schedule()
            save_json(STATE_DIR / "state.json", self.state)
            for _ in range(POLL_S):
                if stop["flag"]:
                    break
                time.sleep(1)
        save_json(STATE_DIR / "state.json", self.state)
        log("scheduler stop (running jobs keep running)")


def status():
    state = load_json(STATE_DIR / "state.json", {}); jobs = {j["id"]: j for j in load_json(STATE_DIR / "jobs.json", [])}
    pidf = STATE_DIR / "sched.pid"
    alive = pidf.exists() and Path(f"/proc/{pidf.read_text().strip()}").exists()
    print(f"scheduler: {'running' if alive else 'stopped'}; state dir {STATE_DIR}")
    print(f"{'job':34s} {'kind':6s} {'status':8s} {'gpu':4s} {'att':3s} {'started':20s} note")
    for jid, j in jobs.items():
        st = state.get(jid, {"status": "pending", "attempts": 0})
        note = ""
        if st["status"] == "pending":
            deps = [d for d in j.get("after", []) if state.get(d, {}).get("status") != "done"]
            wf = j.get("wait_file")
            note = ("after " + ",".join(deps) if deps else "") + (f" wait {Path(wf).name}" if wf and not Path(wf).exists() else "")
        print(f"{jid:34s} {j.get('kind', '-'):6s} {st['status']:8s} {str(st.get('gpu', '')):4s} {st.get('attempts', 0):<3d} {str(st.get('started', ''))[:19]:20s} {note}")
    for i, g in sorted(gpu_snapshot().items()):
        print(f"  gpu {i}: {g['mem']:6d} MiB used, foreign procs {g['foreign_procs']}" + ("  (excluded)" if i in EXCLUDED_GPUS else ""))


def add(path: str):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cur = {j["id"]: j for j in load_json(STATE_DIR / "jobs.json", [])}
    new = json.load(open(path))
    for j in new:
        cur[j["id"]] = j
    save_json(STATE_DIR / "jobs.json", list(cur.values()))
    print(f"jobs: {len(cur)} ({len(new)} added/updated)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "status", "add"]); ap.add_argument("arg", nargs="?")
    a = ap.parse_args()
    if a.cmd == "run":
        Scheduler().run()
    elif a.cmd == "status":
        status()
    else:
        add(a.arg)


if __name__ == "__main__":
    main()
