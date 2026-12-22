"""Replay the graded seeds with course inference code and measure trajectories."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from series import digest, store, EXPS, ROOT
import inference as api

def replay(names):
    device = api.default_torch_device(None)
    cfg = api.registry.get_default_config(api.ENV_NAME)
    api.apply_mjx_overrides_to_playground_cfg(cfg)
    env = api.registry.load(api.ENV_NAME, config=cfg)
    reset = api.jax.jit(env.reset)
    step = api.jax.jit(env.step)
    use_dict = isinstance(env.observation_size, dict)
    starts = {}
    for name in names:
        folder = ROOT/"results"/name
        meta = json.loads((folder/"training.json").read_text())
        evaluation = json.loads((folder/"evaluation.json").read_text())
        checkpoint = ROOT/"runs"/name/meta["checkpoint"]
        if not checkpoint.is_file():
            checkpoint = ROOT/"checkpoints"/name/checkpoint.name
        assert digest(checkpoint)==meta["checkpoint_sha256"]
        api.torch.manual_seed(42)
        runner = api.build_runner(str(checkpoint),device)
        policy = runner.get_inference_policy(device=device)
        records=[]
        for row in evaluation["episodes"]:
            seed=row["seed"]
            rng=api.jax.random.PRNGKey(seed)
            traj,reward,lifted,success,err = api.rollout_single_episode(
                env,policy,rng,cfg.episode_length,use_dict,reset,step)
            qpos=np.stack([np.asarray(s.data.qpos) for s in traj])
            targets=np.stack([api._target_pos(s) for s in traj])
            pos=qpos[:,9:12]
            key=np.concatenate((qpos[0],targets[0]))
            np.testing.assert_array_equal(starts.setdefault(seed,key),key)
            dist=np.linalg.norm(pos-targets,axis=1)
            assert abs(float(dist[-1])-err)<1e-6
            matched=(bool(lifted)==row["lifted"] and bool(success)==row["success"]
                     and round(err,3)==row["distance_rounded_m"] and round(reward,2)==row["reward"])
            def first(cond):
                hits=np.flatnonzero(cond)
                return int(hits[0]) if len(hits) else None
            record=dict(seed=seed,steps=len(traj)-1,matched=matched,
                        reward=reward,grasped=bool(lifted),success=bool(success),
                        box_start_m=pos[0].tolist(),target_m=targets[0].tolist(),
                        box_end_m=pos[-1].tolist(),final_error_m=err,
                        min_error_m=float(dist.min()),peak_z_m=float(pos[:,2].max()),
                        first_lift_step=first(pos[:,2]>api.GRASP_Z_THRESHOLD),
                        first_inside_step=first(dist<api.SUCCESS_THRESHOLD),
                        max_q_change_rad=float(np.linalg.norm(qpos[:,:7]-qpos[0,:7],axis=1).max()),
                        final_q_change_rad=float(np.linalg.norm(qpos[-1,:7]-qpos[0,:7])),
                        max_cube_displacement_m=float(np.linalg.norm(pos-pos[0],axis=1).max()),
                        trace_5_steps=[[i,*[round(float(v),6) for v in pos[i]],round(float(dist[i]),6)]
                                       for i in range(0,len(traj),5)])
            records.append(record)
        print(name,sum(r["matched"] for r in records),"matched of",len(records),flush=True)
        store(folder/"motion.json",dict(dt_s=float(env.dt),episodes=records))
        del runner,policy,traj
        gc.collect()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("experiments",nargs="*")
    args=parser.parse_args()
    assert all(name in EXPS for name in args.experiments)
    replay(args.experiments or list(EXPS))
