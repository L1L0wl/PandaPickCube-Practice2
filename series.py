"""Isolated launches of the four course conditions and one independent experiment."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPS = {
    "baseline": ("", []),
    "max_iters_500": ("", ["--max_iters", "500"]),
    "box_target_strong": ("env_cfg.reward_config.scales.box_target = 40.0", []),
    "qpos_strong": ("env_cfg.reward_config.scales.robot_target_qpos = 30.0", []),
    "box_target_4": ("env_cfg.reward_config.scales.box_target = 4.0", []),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def log(s):
    print(now(),s,flush=True)

def execute(cmd,folder,logfile):
    log(" ".join(cmd))
    with logfile.open('x',encoding='utf-8') as f:
        result = subprocess.run(cmd,cwd=folder,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        print(logfile.read_text(errors="replace")[-1800:],flush=True)
        raise RuntimeError(f"Exit {result.returncode} in {logfile}")

def store(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def run(name):
    patch,extra=EXPS[name]
    out=ROOT/"results"/name
    out.mkdir(exist_ok=True,parents=True)
    folder=ROOT/"runs"/name
    folder.mkdir(exist_ok=True,parents=True)
    checkpoint_dir=folder/"logs"/name
    iters=int(extra[1]) if extra else 1001
    dest=checkpoint_dir/f"model_{iters-1}.pt"
    trainlog=out/"training.txt"
    meta=out/"training.json"
    if not meta.exists():
        if trainlog.exists() or checkpoint_dir.exists():
            raise RuntimeError(f"Inspect incomplete {name} in {folder} before repeating")
        for src in ("inference.py","config.py","device_utils.py"):
            shutil.copy2(ROOT/src,folder/src)
        source=(ROOT/"train.py").read_text()
        point="    raw_env = registry.load(ENV_NAME, config=env_cfg)"
        assert source.count(point)==1
        if patch:
            source=source.replace(point, "    "+patch+"\n"+point)
        (folder/"train.py").write_text(source)
        cmd=["python3","train.py",*extra,"--exp_name",name]
        start=now()
        execute(cmd,folder,trainlog)
        assert dest.is_file()
        elapsed=re.findall(r"Обучение завершено за (\d+) с",trainlog.read_text(errors="replace"))
        assert len(elapsed)==1
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        tb=EventAccumulator(str(checkpoint_dir),size_guidance={"scalars":0})
        tb.Reload()
        tag=next(tag for tag in tb.Tags()["scalars"] if tag.lower()=="train/mean_reward")
        series=tb.Scalars(tag)
        assert series[-1].step==iters-1
        (out/"curve.csv").write_text("iteration,mean_reward,wall_time\n"+"".join(
          f"{r.step},{r.value},{r.wall_time}\n" for r in series))
        shutil.copy2(checkpoint_dir/"config.json",out/"config.json")
        for ev in checkpoint_dir.glob('events.out.tfevents.*'):
            shutil.copy2(ev,out/"events.out.tfevents.training")
        store(meta,dict(name=name,command=" ".join(cmd),patch=patch,started=start,
          finished=now(),last_iteration=iters-1,mean_reward=series[-1].value,seconds=int(elapsed[0]),
          checkpoint=str(dest.relative_to(folder)),checkpoint_sha256=digest(dest),
          train_sha256=digest(folder/"train.py")))
    assert digest(dest)==json.loads(meta.read_text())["checkpoint_sha256"]
    summary=out/"evaluation.json"
    if summary.is_file():
        log(f"Already complete: {name}")
        return
    evallog=out/"inference.txt"
    command=["python3","inference.py","--checkpoint",str(dest.relative_to(folder)),"--episodes","10","--record","episodes.mp4"]
    execute(command,folder,evallog)
    output=evallog.read_text(errors='replace')
    ep=re.findall(r"Эпизод (\d+)/10: reward = ([\d.-]+), захват: (.), успех: (.) \(расстояние до цели = ([\d.]+) м",output)
    assert len(ep)==10
    rows=[dict(episode=int(i),seed=41+int(i),reward=float(r),lifted=g=="✔",success=s=="✔",
        distance_rounded_m=float(d)) for i,r,g,s,d in ep]
    successes=sum(r["success"] for r in rows)
    assert f"success rate = {successes}/10" in output
    assert (folder/"episodes.mp4").is_file()
    shutil.copy2(folder/"episodes.mp4",out/"episodes.mp4")
    store(summary,dict(command=" ".join(command),successes=successes,
        lifts=sum(r["lifted"] for r in rows),episodes=rows))
    log(f"{name} success {successes}/10")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("experiments",nargs="*")
    args=ap.parse_args()
    names=args.experiments or list(EXPS)
    if not all(x in EXPS for x in names):
        sys.exit("Unknown experiment")
    assert digest(ROOT/"PLAN.md")== (ROOT/"results/plan_created.txt").read_text().splitlines()[1].split()[0]
    for name in names:
        run(name)
    log("Series completed")

