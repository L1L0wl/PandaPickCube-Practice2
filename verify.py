"""Audit the five complete training runs against the published experiment records."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from series import EXPS, ROOT, digest

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def verify():
    expected=(ROOT/'results'/'plan_created.txt').read_text().splitlines()[1].split()[0]
    assert digest(ROOT/'PLAN.md')==expected
    starts,baseline_cfg={},None
    for name,(patch,flags) in EXPS.items():
        folder=ROOT/'results'/name
        train=read(folder/'training.json')
        cfg=read(folder/'config.json')
        report=read(folder/'evaluation.json')
        assert train['name']==name and train['patch']==patch
        assert train['command']==' '.join(['python3','train.py',*flags,'--exp_name',name])
        iters=int(flags[1]) if flags else 1001
        assert cfg.pop('max_iterations')==iters
        assert train['last_iteration']==iters-1 and cfg['seed']==1 and cfg['num_steps_per_env']==40
        assert cfg['algorithm']['learning_rate']==0.001
        if baseline_cfg is None:
            baseline_cfg=cfg
        assert cfg==baseline_cfg
        weights=ROOT/'checkpoints'/name/Path(train['checkpoint']).name
        if not weights.exists():
            weights=ROOT/'runs'/name/train['checkpoint']
        assert weights.name==f'model_{iters-1}.pt' and digest(weights)==train['checkpoint_sha256']
        if (ROOT/'train.py').is_file():
            source=(ROOT/'train.py').read_text()
            before='    raw_env = registry.load(ENV_NAME, config=env_cfg)'
            if patch:
                source=source.replace(before, '    '+patch+'\n'+before)
            assert hashlib.sha256(source.encode()).hexdigest()==train['train_sha256']
        text=(folder/'training.txt').read_text()
        assert 'Параллельных сред: 4096' in text and 'cuda:0' in text
        assert f"Обучение завершено за {train['seconds']} с" in text
        assert abs(float(re.findall(r'Mean reward:\s+([0-9.-]+)',text)[-1])-train['mean_reward'])<0.006
        tb=EventAccumulator(str(folder),size_guidance={'scalars':0})
        tb.Reload()
        values=tb.Scalars('Train/mean_reward')
        with (folder/'curve.csv').open() as f:
            curve=list(csv.DictReader(f))
        assert len(curve)==len(values)
        assert all(int(r['iteration'])==v.step and float(r['mean_reward'])==v.value
                   for r,v in zip(curve,values))
        assert values[-1].step==iters-1 and values[-1].value==train['mean_reward']
        episodes=report['episodes']
        assert [r['seed'] for r in episodes]==list(range(42,52))
        assert [r['episode'] for r in episodes]==list(range(1,11))
        assert sum(int(r['lifted']) for r in episodes)==report['lifts']
        assert sum(int(r['success']) for r in episodes)==report['successes']
        inference=(folder/'inference.txt').read_text()
        assert f"success rate = {report['successes']}/10" in inference
        assert report['command']==f"python3 inference.py --checkpoint {train['checkpoint']} --episodes 10 --record episodes.mp4"
        motion=read(folder/'motion.json')
        assert len(motion['episodes'])==10
        nframes=0
        for raw,detail in zip(episodes,motion['episodes']):
            assert raw['seed']==detail['seed'] and detail['matched']
            assert raw['success']==(detail['final_error_m']<0.05)
            assert raw['lifted']==(detail['peak_z_m']>0.2)
            assert raw['distance_rounded_m']==round(detail['final_error_m'],3)
            pair=(detail['box_start_m'],detail['target_m'])
            assert starts.setdefault(raw['seed'],pair)==pair
            nframes+=detail['steps']//2+1
        movie=folder/'episodes.mp4'
        frames=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=nb_frames','-of','csv=p=0',str(movie)]))
        assert frames==nframes
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(movie),'-f','null','-'],check=True)
        print(f"{name:20} {len(curve)} points   {train['mean_reward']:8.2f}  {train['seconds']} s"
              f"   {report['successes']}/10 successes   {report['lifts']}/10 lifts   {frames} frames")
    print('All 5 runs, 50 evaluation episodes and 50 replays checked.')

if __name__=="__main__":
    verify()
