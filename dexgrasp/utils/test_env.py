import torch
import statistics
import torch.nn.functional as F
from utils.torch_jit_utils import *
import numpy as np
import json
import os
import time


# remove(56,84), (149-179), [84-149]->(5,13)->cut->(5,7)->(1,35), (216-222) : 222-28-30-30-6=94
def obs_process(observation,pro_dim=128):
    """
    observation =(N,2582) or (n_obs_steps, N, 2582)
    """

    reshape84_149_part =torch.arange(84,149).reshape(5,13) #
    remove_indice_part = reshape84_149_part[:,-6:].reshape(-1) #fingertips pos&ang vel 30

    remmove28_56 = torch.arange(28,56) # shadow vel 28
    remove56_84 = torch.arange(56,84) # shadow force 28

    remove149_179 = torch.arange(149, 179) #finger force 30
    remove216_222 = torch.arange(216, 222) #obj pos&ang vel 6

    index_to_remove = torch.cat([remove56_84,remove149_179])
    if pro_dim==134:
        final_indice_remove = torch.cat([index_to_remove, remove_indice_part])
    elif pro_dim==128:
        final_indice_remove = torch.cat([index_to_remove, remove_indice_part, remove216_222])
    elif pro_dim==100:
        final_indice_remove = torch.cat([index_to_remove, remove_indice_part, remove216_222, remmove28_56])


    all_indices = torch.arange(2582)

    mask = ~torch.isin(all_indices, final_indice_remove)
    filter_observation = observation[...,mask]
    return filter_observation


def extract_tactile_force(observation):
    force_indices = torch.as_tensor(
        [149, 150, 151, 155, 156, 157, 161, 162, 163, 167, 168, 169, 173, 174, 175],
        device=observation.device,
        dtype=torch.long,
    )
    return observation.index_select(-1, force_indices).reshape(*observation.shape[:-1], 5, 3)


def force_tactile_enabled():
    return str(os.environ.get("DEXGRASP_FORCE_TACTILE", "0")).lower() in {"1", "true", "yes", "on"}


def env_flag(name, default="0"):
    return str(os.environ.get(name, default)).lower() in {"1", "true", "yes", "on"}


def tactile_probe_output_path():
    path = os.environ.get("DEXGRASP_TACTILE_PROBE_PATH")
    if path:
        return path
    if env_flag("DEXGRASP_RECORD_TACTILE_PROBE", "0"):
        return os.path.join(os.getcwd(), "results", "tactile_probe.jsonl")
    return ""


def object_code_for_env(task, env_id, fallback):
    object_idxs = getattr(task, "object_idxs", None)
    object_code_list = getattr(task, "object_code_list", None)
    if object_code_list is None:
        object_code_list = task.cfg.get("env", {}).get("object_code_dict", [])
    object_index = None
    if object_idxs is not None and env_id < len(object_idxs):
        object_index = object_idxs[env_id]
        if torch.is_tensor(object_index):
            object_index = int(object_index.detach().cpu().item())
        else:
            object_index = int(object_index)
    if object_index is not None and object_code_list and 0 <= object_index < len(object_code_list):
        return str(object_code_list[object_index]), object_index
    return str(fallback), object_index


@torch.no_grad()
def test_env(args, task, env, model, bc_model_name,obj_id, global_feat=None,use_gt=False, use_part_gt=False):
    video_recorders = []
    video_record_paths = []
    record_stride = int(os.environ.get("DEXGRASP_RECORD_VIDEO_STRIDE", "2"))
    if os.environ.get("DEXGRASP_RECORD_VIDEO") == "1":
        from isaacgym import gymapi
        import imageio

        out_dir = os.environ.get("DEXGRASP_RECORD_VIDEO_DIR", "./results/videos")
        os.makedirs(out_dir, exist_ok=True)
        env_ids = [
            int(x) for x in os.environ.get("DEXGRASP_RECORD_ENV_IDS", "0").split(",")
            if x.strip()
        ]
        width = int(os.environ.get("DEXGRASP_RECORD_WIDTH", "640"))
        height = int(os.environ.get("DEXGRASP_RECORD_HEIGHT", "480"))
        for env_id in env_ids:
            if env_id < 0 or env_id >= task.num_envs:
                continue
            cam_props = gymapi.CameraProperties()
            cam_props.width = width
            cam_props.height = height
            cam_handle = task.gym.create_camera_sensor(task.envs[env_id], cam_props)
            cam_pos = gymapi.Vec3(0.75, -0.85, 0.95)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.62)
            task.gym.set_camera_location(cam_handle, task.envs[env_id], cam_pos, cam_target)
            safe_obj_id = obj_id.replace("/", "_")
            video_path = os.path.join(out_dir, f"{safe_obj_id}_env{env_id}.mp4")
            writer = imageio.get_writer(video_path, fps=int(os.environ.get("DEXGRASP_RECORD_FPS", "30")))
            video_recorders.append((env_id, cam_handle, writer, width, height))
            video_record_paths.append(video_path)
        if video_record_paths:
            print("record_video_paths:", video_record_paths)

    if use_gt or use_part_gt:
        gt_actions = torch.tensor(task.obj_trajs_info['grasp_seqs']).to('cuda')
    # traj_obs = torch.tensor(task.obj_trajs_info['obs']).to('cuda')

    model.eval()
    pro_dim = task.cfg['env']['obs_dim']['prop']
    maxlen = 50000
    cur_reward_sum = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    cur_episode_length = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    cur_success = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    cur_success_done_sum = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)

    task.reset_buf = torch.ones(task.num_envs, device=task.device, dtype=torch.long)
    task.progress_buf = torch.zeros(task.num_envs, device=task.device, dtype=torch.long)
    current_obs_state = env.reset()
    current_tactile_force = None
    tactile_probe_path = tactile_probe_output_path()
    tactile_probe_enabled = bool(tactile_probe_path)
    probe_count = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_delta_count = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_force_sum = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_force_max = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_delta_sum = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_delta_max = torch.zeros(task.num_envs, dtype=torch.float, device=args.rl_device)
    probe_finger_sum = torch.zeros(task.num_envs, 5, dtype=torch.float, device=args.rl_device)
    probe_finger_max = torch.zeros(task.num_envs, 5, dtype=torch.float, device=args.rl_device)
    probe_success_ever = torch.zeros(task.num_envs, dtype=torch.bool, device=args.rl_device)
    probe_prev_force = None

    def tactile_probe_update(force):
        nonlocal probe_prev_force
        if not tactile_probe_enabled or force is None:
            return
        force = force.detach()
        force_norm = force.norm(dim=-1)
        env_force_mean = force_norm.mean(dim=-1)
        env_force_max = force_norm.max(dim=-1).values
        probe_count.add_(1.0)
        probe_force_sum.add_(env_force_mean)
        probe_force_max.copy_(torch.maximum(probe_force_max, env_force_max))
        probe_finger_sum.add_(force_norm)
        probe_finger_max.copy_(torch.maximum(probe_finger_max, force_norm))
        if probe_prev_force is not None:
            delta_norm = (force - probe_prev_force).norm(dim=-1)
            env_delta_mean = delta_norm.mean(dim=-1)
            env_delta_max = delta_norm.max(dim=-1).values
            probe_delta_count.add_(1.0)
            probe_delta_sum.add_(env_delta_mean)
            probe_delta_max.copy_(torch.maximum(probe_delta_max, env_delta_max))
        probe_prev_force = force.clone()

    def tactile_probe_write(final_iter, succ_sum, succ_rate):
        if not tactile_probe_enabled:
            return
        count = probe_count.clamp_min(1.0)
        delta_count = probe_delta_count.clamp_min(1.0)
        force_mean = (probe_force_sum / count).detach().cpu().numpy()
        force_max = probe_force_max.detach().cpu().numpy()
        delta_mean = (probe_delta_sum / delta_count).detach().cpu().numpy()
        delta_max = probe_delta_max.detach().cpu().numpy()
        finger_mean = (probe_finger_sum / count.unsqueeze(-1)).detach().cpu().numpy()
        finger_max = probe_finger_max.detach().cpu().numpy()
        success_ever = probe_success_ever.detach().cpu().numpy().astype(np.int64)
        final_success = (task.successes > 0).detach().cpu().numpy().astype(np.int64)
        rows = []
        for env_id in range(task.num_envs):
            object_code, object_index = object_code_for_env(task, env_id, obj_id)
            rows.append(
                {
                    "env_id": int(env_id),
                    "object_index": None if object_index is None else int(object_index),
                    "object_code": object_code,
                    "success": int(success_ever[env_id]),
                    "final_success": int(final_success[env_id]),
                    "force_mean_norm": float(force_mean[env_id]),
                    "force_max_norm": float(force_max[env_id]),
                    "delta_mean_norm": float(delta_mean[env_id]),
                    "delta_max_norm": float(delta_max[env_id]),
                    "force_finger_mean_norm": [float(x) for x in finger_mean[env_id].tolist()],
                    "force_finger_max_norm": [float(x) for x in finger_max[env_id].tolist()],
                    "num_force_samples": int(probe_count[env_id].detach().cpu().item()),
                    "num_delta_samples": int(probe_delta_count[env_id].detach().cpu().item()),
                }
            )
        record = {
            "run_label": os.environ.get("DEXGRASP_RESULT_SUFFIX", ""),
            "obj_id_arg": obj_id,
            "bc_model_name": bc_model_name,
            "num_envs": int(task.num_envs),
            "final_iter": int(final_iter),
            "reported_success_sum": float(succ_sum.detach().cpu().item() if torch.is_tensor(succ_sum) else succ_sum),
            "reported_success_rate": float(succ_rate.detach().cpu().item() if torch.is_tensor(succ_rate) else succ_rate),
            "rows": rows,
        }
        probe_dir = os.path.dirname(tactile_probe_path)
        if probe_dir:
            os.makedirs(probe_dir, exist_ok=True)
        with open(tactile_probe_path, "a", encoding="utf-8") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")
        print("tactile_probe_wrote:", tactile_probe_path)

    if current_obs_state.shape[-1] == 2582:
        current_tactile_force = extract_tactile_force(current_obs_state)
        tactile_probe_update(current_tactile_force)
    elif force_tactile_enabled():
        raise RuntimeError("force tactile rollout requires raw 2582-D env observation before obs_process")
    elif tactile_probe_enabled:
        print("tactile_probe_disabled: raw 2582-D observation unavailable at reset")
    # current_obs_state= traj_obs[:,0]
    if current_obs_state.shape[-1]==2582:
        current_obs_state = obs_process(current_obs_state,pro_dim=pro_dim) #2582->2488 if LitDP3Model: (2,N, 2488); LitBCModel: (N, 2488)
    if len(current_obs_state.size())==3 or len(current_obs_state.size())==4:
        current_obs_state = current_obs_state.transpose(0,1) #(N, 2, 2488)
    a=1
    if bc_model_name=='ActorCriticPNG':
        current_obs_state = torch.cat([current_obs_state[:,:pro_dim], global_feat.repeat(task.num_envs,1)], dim=-1)
        a=1

    reward_sum = []
    episode_length = []

    success_sum_list = []
    success_done_list = []

    i=0
    if model.__class__.__name__ == 'LitDP3Model':
        if model.args.use_orig_encoder:
            unactions = torch.tensor(task.obj_trajs_info['vis_unscale_actions'])[:,0:1,:]\
                .repeat(1,model.args.n_obs_steps,1).to(current_obs_state.device)#(N,2,28)
            a=1

    pred_actions = []
    sim_actions = []
    profile_enabled = os.environ.get("DEXGRASP_ROLLOUT_PROFILE", "0") == "1"
    profile_target_ms = float(os.environ.get("DEXGRASP_ROLLOUT_PROFILE_TARGET_MS", "70"))
    profile_warmup_steps = int(os.environ.get("DEXGRASP_ROLLOUT_PROFILE_WARMUP_STEPS", "5"))
    profile_stats = {
        "policy_ms": [],
        "env_step_ms": [],
        "obs_process_ms": [],
        "bookkeeping_ms": [],
        "loop_ms": [],
    }

    def profile_now():
        if profile_enabled and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def profile_add(key, start, step_idx):
        if not profile_enabled:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if step_idx >= profile_warmup_steps:
            profile_stats[key].append((time.perf_counter() - start) * 1000.0)

    def profile_summary(label):
        if not profile_enabled:
            return
        print(
            "rollout_profile_start: label={}, target_ms={}, warmup_steps={}, measured_steps={}".format(
                label, profile_target_ms, profile_warmup_steps, len(profile_stats.get("loop_ms", []))
            )
        )
        for key in ["policy_ms", "env_step_ms", "obs_process_ms", "bookkeeping_ms", "loop_ms"]:
            values = profile_stats.get(key, [])
            if len(values) == 0:
                print("rollout_profile {}: no_samples".format(key))
                continue
            arr = np.asarray(values, dtype=np.float64)
            mean_ms = float(np.mean(arr))
            print(
                "rollout_profile {}: mean_ms={:.3f}, p50_ms={:.3f}, p95_ms={:.3f}, p99_ms={:.3f}, max_ms={:.3f}, effective_hz={:.2f}, deadline_miss_rate={:.4f}".format(
                    key,
                    mean_ms,
                    float(np.percentile(arr, 50)),
                    float(np.percentile(arr, 95)),
                    float(np.percentile(arr, 99)),
                    float(np.max(arr)),
                    1000.0 / mean_ms if mean_ms > 0 else float("inf"),
                    float(np.mean(arr > profile_target_ms)),
                )
            )

    action_chunk_mode = (
        model.__class__.__name__ == 'LitBCModel'
        and bc_model_name in {
            'ActorCriticDexRepTemporalActionChunk',
            'DexRepDiffusionChunkPolicy',
        }
    )
    if action_chunk_mode:
        action_exec_horizon = int(os.environ.get("DEXGRASP_ACTION_EXEC_HORIZON", "1"))
        if action_exec_horizon < 1:
            raise ValueError("DEXGRASP_ACTION_EXEC_HORIZON must be >= 1")
        chunk_history_len = int(getattr(model.model, "n_obs_steps", os.environ.get("DEXGRASP_TEMPORAL_HISTORY", 4)))
        chunk_horizon = int(getattr(model.model, "action_chunk_horizon", os.environ.get("DEXGRASP_ACTION_CHUNK_HORIZON", 4)))
        chunk_exec_len = min(action_exec_horizon, chunk_horizon)
        chunk_te_mode = os.environ.get("DEXGRASP_ACTION_CHUNK_TEMPORAL_ENSEMBLE", "1") == "1"
        chunk_te_weight_mode = os.environ.get("DEXGRASP_ACTION_CHUNK_TE_WEIGHT_MODE", "act").lower()
        chunk_te_coeff = float(os.environ.get("DEXGRASP_ACTION_CHUNK_TE_COEFF", "0.01"))
        if len(current_obs_state.size()) != 2:
            raise ValueError("action chunk rollout expects current_obs_state shape (N,D)")
        chunk_history = current_obs_state.unsqueeze(1).repeat(1, chunk_history_len, 1).detach().clone()
        chunk_tactile_force = None
        if current_tactile_force is not None:
            chunk_tactile_force = current_tactile_force.unsqueeze(1).repeat(1, chunk_history_len, 1, 1).detach().clone()
        action_dim = int(getattr(model.model, "action_dim", 28))
        if chunk_te_mode:
            if chunk_te_weight_mode == "uniform":
                te_offset_weights = torch.ones(chunk_horizon, dtype=current_obs_state.dtype, device=current_obs_state.device)
            elif chunk_te_weight_mode == "recent":
                offsets = torch.arange(chunk_horizon, dtype=current_obs_state.dtype, device=current_obs_state.device)
                te_offset_weights = torch.exp(-chunk_te_coeff * offsets)
            elif chunk_te_weight_mode == "act":
                offsets = torch.arange(chunk_horizon, dtype=current_obs_state.dtype, device=current_obs_state.device)
                te_offset_weights = torch.exp(-chunk_te_coeff * offsets)
            elif chunk_te_weight_mode == "old_act":
                offsets = torch.arange(chunk_horizon, dtype=current_obs_state.dtype, device=current_obs_state.device)
                te_offset_weights = torch.exp(-chunk_te_coeff * (chunk_horizon - 1 - offsets))
            else:
                raise ValueError("DEXGRASP_ACTION_CHUNK_TE_WEIGHT_MODE must be uniform/recent/act/old_act")
            te_offset_weights = te_offset_weights.reshape(1, chunk_horizon, 1)
            te_action_sum = torch.zeros(task.num_envs, chunk_horizon, action_dim, dtype=current_obs_state.dtype, device=current_obs_state.device)
            te_weight_sum = torch.zeros(task.num_envs, chunk_horizon, 1, dtype=current_obs_state.dtype, device=current_obs_state.device)
        else:
            action_queue = torch.zeros(task.num_envs, chunk_exec_len, action_dim, dtype=current_obs_state.dtype, device=current_obs_state.device)
            action_queue_pos = torch.zeros(task.num_envs, dtype=torch.long, device=current_obs_state.device)
            action_queue_len = torch.zeros(task.num_envs, dtype=torch.long, device=current_obs_state.device)
        chunk_policy_calls = 0
        chunk_history_updates = 0
        chunk_env_steps = 0
        chunk_action_min = []
        chunk_action_max = []
        chunk_action_mean = []
        chunk_raw_action_min = []
        chunk_raw_action_max = []
        chunk_clamp_hits = []
        chunk_debug = os.environ.get("DEXGRASP_ACTION_CHUNK_HISTORY_DEBUG", "0") == "1"
        if chunk_debug:
            print(
                "action_chunk_start: history_len={}, chunk_horizon={}, exec_horizon={}, exec_len={}, temporal_ensemble={}, te_weight_mode={}, te_coeff={}".format(
                    chunk_history_len,
                    chunk_horizon,
                    action_exec_horizon,
                    chunk_exec_len,
                    chunk_te_mode,
                    chunk_te_weight_mode,
                    chunk_te_coeff,
                )
            )


    while len(reward_sum) < maxlen:
        loop_t0 = profile_now()
        policy_t0 = loop_t0
        # print(f'Frame {i+1} ---------------')
        # ep_infos = []
        # actions, state, obs_feat = actor.act_inference(current_obs_state)

        if model.__class__.__name__ == 'LitDP3Model':
            input_dict = {'obs': current_obs_state}
            if model.args.use_orig_encoder:
                input_dict['actions']=unactions
            actions_dict = model.model.predict_action(input_dict) #obs: (N,2, 2488) actions: (N,3, 28)
            actions = actions_dict['natcion'].squeeze(0).transpose(0,1) #actions: (3,N, 28)naction_pred

        elif model.__class__.__name__ == 'LitBCModel':
            if action_chunk_mode:
                if chunk_te_mode:
                    chunk_actions = model.model.act_inference(chunk_history, tactile_force=chunk_tactile_force)
                    if chunk_actions.dim() != 3:
                        raise ValueError("action chunk policy must return (B,H,A), got {}".format(chunk_actions.shape))
                    add_len = min(chunk_horizon, chunk_actions.size(1))
                    te_action_sum[:, :add_len] += chunk_actions[:, :add_len].detach() * te_offset_weights[:, :add_len]
                    te_weight_sum[:, :add_len] += te_offset_weights[:, :add_len]
                    actions = te_action_sum[:, 0] / te_weight_sum[:, 0].clamp_min(1e-6)
                    chunk_policy_calls += 1
                else:
                    plan_ids = torch.where(action_queue_pos >= action_queue_len)[0]
                    if plan_ids.numel() > 0:
                        plan_tactile = chunk_tactile_force[plan_ids] if chunk_tactile_force is not None else None
                        chunk_actions = model.model.act_inference(chunk_history[plan_ids], tactile_force=plan_tactile)
                        if chunk_actions.dim() != 3:
                            raise ValueError("action chunk policy must return (B,H,A), got {}".format(chunk_actions.shape))
                        exec_len = min(chunk_exec_len, chunk_actions.size(1))
                        action_queue[plan_ids, :exec_len] = chunk_actions[:, :exec_len].detach()
                        action_queue_pos[plan_ids] = 0
                        action_queue_len[plan_ids] = exec_len
                        chunk_policy_calls += 1
                    env_ids = torch.arange(task.num_envs, dtype=torch.long, device=current_obs_state.device)
                    actions = action_queue[env_ids, action_queue_pos]
                    action_queue_pos += 1
                chunk_action_min.append(float(actions.min().detach().cpu()))
                chunk_action_max.append(float(actions.max().detach().cpu()))
                chunk_action_mean.append(float(actions.mean().detach().cpu()))
                if hasattr(model.model, "_last_action_stats") and model.model._last_action_stats:
                    last_stats = model.model._last_action_stats
                    if "raw_min" in last_stats:
                        chunk_raw_action_min.append(float(last_stats["raw_min"]))
                    if "raw_max" in last_stats:
                        chunk_raw_action_max.append(float(last_stats["raw_max"]))
                    if "clamp_hit_rate" in last_stats:
                        chunk_clamp_hits.append(float(last_stats["clamp_hit_rate"]))
            else:
                actions = model.model.act_inference(current_obs_state, tactile_force=current_tactile_force)
                a=1
        pre_env_actions = actions
        env_clamp_hit = (pre_env_actions.lt(-1) | pre_env_actions.gt(1)).float().mean()
        if action_chunk_mode:
            chunk_clamp_hits.append(float(env_clamp_hit.detach().cpu()))
        actions = pre_env_actions.clamp(-1,1)
        profile_add("policy_ms", policy_t0, i)
        if use_gt or use_part_gt:
            if use_part_gt and i>5:
                pass
            elif len(current_obs_state.size())==3:
                actions_gt = unscale(gt_actions[:, i*3:i*3+3], task.shadow_hand_dof_lower_limits, task.shadow_hand_dof_upper_limits)
                actions = actions_gt.transpose(0,1)
            else:
                actions_gt = unscale(gt_actions[:, i], task.shadow_hand_dof_lower_limits, task.shadow_hand_dof_upper_limits)
                actions = actions_gt
            a=1

        # actions = torch.zeros_like(actions).to('cuda')

        # Step the vec_environment
        # next_obs, rews, dones, infos = vec_env.step(actions)

        env_step_t0 = profile_now()
        if model.__class__.__name__ == 'LitDP3Model':
            nsteps = len(actions)
            obs_buf, pred_actions_now, sim_actions_now,_ = env.step(actions, i*nsteps) #(2, N, 2488)
            pred_actions.extend(pred_actions_now)
            sim_actions.extend(sim_actions_now)
            next_obs = obs_buf.transpose(0,1).clone() #(N, 2, 2488)
            next_tactile_force = None
        elif model.__class__.__name__ == 'LitBCModel':
            if i>30 and env.task.cfg['env']['use_pre_fixed_actions']: #40
                actions = env.task.get_pre_target_actions(actions,i)
            env.task.step(actions, i+1)
            next_obs = env.task.obs_buf.clone()# (B,2580)
            if next_obs.shape[-1] == 2582:
                next_tactile_force = extract_tactile_force(next_obs)
                tactile_probe_update(next_tactile_force)
            elif force_tactile_enabled():
                raise RuntimeError("force tactile rollout requires raw 2582-D env observation at env step")
            else:
                next_tactile_force = None
            # next_obs = traj_obs[:, i]
        profile_add("env_step_ms", env_step_t0, i)

        if video_recorders and i % record_stride == 0:
            task.gym.fetch_results(task.sim, True)
            task.gym.step_graphics(task.sim)
            task.gym.render_all_camera_sensors(task.sim)
            from isaacgym import gymapi
            for env_id, cam_handle, writer, width, height in video_recorders:
                img = task.gym.get_camera_image(task.sim, task.envs[env_id], cam_handle, gymapi.IMAGE_COLOR)
                img = np.asarray(img, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
                writer.append_data(img)

        # next_obs_gt = obs_process(traj_obs[:,i+1],pro_dim=pro_dim)
        # next_obs[:,185:209] = scale(next_obs[:,185:209], task.shadow_hand_dof_lower_limits[:24], task.shadow_hand_dof_upper_limits[:24])
        obs_process_t0 = profile_now()
        if next_obs.shape[-1] == 2582:
            next_obs = obs_process(next_obs,pro_dim=pro_dim) #2582->2488
        # next_obs_gt = obs_process(next_obs_gt,pro_dim=pro_dim)
        a=1
        profile_add("obs_process_ms", obs_process_t0, i)

        bookkeeping_t0 = profile_now()
        if bc_model_name == 'ActorCriticPNG':
            next_obs = torch.cat([next_obs[:,:pro_dim], global_feat.repeat(task.num_envs,1)], dim=-1)
        rews = env.task.rew_buf.clone() #(B, )
        dones = env.task.reset_buf.clone() #(B, )

        # next_states = vec_env.get_state()
        # Record the transition
        # storage.add_transitions(state, obs_feat, actions_expert, rews, dones)
        current_obs_state.copy_(next_obs) #(B, 2582)
        current_tactile_force = next_tactile_force
        if action_chunk_mode:
            chunk_history = torch.cat([chunk_history[:, 1:], next_obs.unsqueeze(1).detach()], dim=1)
            if chunk_tactile_force is not None and next_tactile_force is not None:
                chunk_tactile_force = torch.cat([chunk_tactile_force[:, 1:], next_tactile_force.unsqueeze(1).detach()], dim=1)
            if chunk_te_mode:
                te_action_sum = torch.cat([te_action_sum[:, 1:], torch.zeros_like(te_action_sum[:, :1])], dim=1)
                te_weight_sum = torch.cat([te_weight_sum[:, 1:], torch.zeros_like(te_weight_sum[:, :1])], dim=1)
            chunk_history_updates += 1
            chunk_env_steps += 1

        if model.__class__.__name__ == 'LitDP3Model':
            if model.args.use_orig_encoder:
                unactions.copy_(actions.transpose(0,1)[:,-model.args.n_obs_steps:,:]) #(N,n_obs_steps,28)
                # unactions.copy_(task.unactions.unsqueeze(1).repeat(1,model.args.n_obs_steps,1)) #(N,n_obs_steps,28)
                a=1

        # current_obs_state = traj_obs[:,i+1]
        # current_obs_state = obs_process(current_obs_state,pro_dim=pro_dim)  # 2582->2488

        # Book keeping
        # ep_infos.append(infos)
        cur_reward_sum[:] += rews
        cur_episode_length[:] += 1

        new_ids = (dones > 0).nonzero(as_tuple=False)
        if (
            model.__class__.__name__ == 'LitBCModel'
            and hasattr(model.model, 'reset_history')
            and new_ids.numel() > 0
        ):
            model.model.reset_history(new_ids.reshape(-1))
        if action_chunk_mode and new_ids.numel() > 0:
            reset_ids = new_ids.reshape(-1)
            chunk_history[reset_ids] = next_obs[reset_ids].unsqueeze(1).repeat(1, chunk_history_len, 1)
            if chunk_tactile_force is not None and next_tactile_force is not None:
                chunk_tactile_force[reset_ids] = next_tactile_force[reset_ids].unsqueeze(1).repeat(1, chunk_history_len, 1, 1)
            if chunk_te_mode:
                te_action_sum[reset_ids] = 0
                te_weight_sum[reset_ids] = 0
            else:
                action_queue_pos[reset_ids] = 0
                action_queue_len[reset_ids] = 0
        success_ = torch.where(task.successes==1)[0]*1 #(B, )

        cur_success[:] = task.successes #torch.where(task.successes==1)[0]*1
        if tactile_probe_enabled:
            probe_success_ever.copy_(torch.logical_or(probe_success_ever, task.successes > 0))
        cur_success_done_sum[new_ids] = cur_success[new_ids]
        profile_add("bookkeeping_ms", bookkeeping_t0, i)
        profile_add("loop_ms", loop_t0, i)
        if task.successes.sum()>0:
            print('name={}, iter={}, N_seq={}, success_num:{}'.format(obj_id, i ,task.num_envs, task.successes.sum()))
            a=1
        else:
            print('name={}, iter={}, N_seq={}, None'.format(obj_id, i ,task.num_envs))
            a=1
        reward_sum.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
        episode_length.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
        # successes.extend(infos['successes'][new_ids.cpu()][:, 0].cpu().numpy().tolist())

        success_sum_list.append(cur_success.cpu().numpy().sum())
        success_done_list.append(cur_success[new_ids].cpu().numpy())

        # if len(new_ids) > 0:
        if (i>15 and model.__class__.__name__ == 'LitDP3Model') or (i>120 and model.__class__.__name__ == 'LitBCModel'):
            print('-' * 20)
            # donw_succ = torch.zeros(task.num_envs)
            # succ_rate = statistics.mean(cur_success.cpu().numpy())
            # donw_succ_rate = cur_success_done_sum.sum()/len(new_ids)
            succ_sum = max(success_sum_list)
            succ_rate = succ_sum/task.num_envs

            print(f'Mean Success {obj_id}::> {succ_rate.item() * 100:.2f}')

            result_desc = 'name={}, N_seq={}, success_num:{},success_rate:{}'.format(obj_id,task.num_envs, succ_sum, succ_rate)
            print(result_desc)
            success_env_ids = torch.where(task.successes > 0)[0].detach().cpu().numpy().tolist()
            print("success_env_ids:", success_env_ids)
            tactile_probe_write(i, succ_sum, succ_rate)
            if video_record_paths:
                summary_path = os.path.join(os.path.dirname(video_record_paths[0]), f"{obj_id.replace('/', '_')}_summary.txt")
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write(result_desc + "\n")
                    f.write("success_env_ids: " + ",".join(map(str, success_env_ids)) + "\n")
                    f.write("video_paths:\n" + "\n".join(video_record_paths) + "\n")
            break
            # print(f'Done Mean Success {obj_id}::> {donw_succ_rate * 100:.2f}')
        i+=1

        cur_reward_sum[new_ids] = 0
        cur_episode_length[new_ids] = 0
        cur_success_done_sum[new_ids] = 0
        if i>300:
            break

    # pred_actions = torch.stack(pred_actions, dim=0).transpose(0, 1)[:, :100]
    # sim_actions = torch.stack(sim_actions,dim=0).transpose(0,1)[:, :100]
    # data_dict = {'pred_actions': pred_actions, 'sim_actions': sim_actions}
    # if args.save_traj:
    #     np.save('./results/{}.npy'.format(obj_id), data_dict, allow_pickle=True)


    for _, _, writer, _, _ in video_recorders:
        writer.close()

    if action_chunk_mode and chunk_debug:
        action_stats = "no_actions"
        if chunk_action_min:
            clamp_hit_rate = float(np.mean(np.asarray(chunk_clamp_hits))) if chunk_clamp_hits else 0.0
            raw_min = float(np.min(np.asarray(chunk_raw_action_min))) if chunk_raw_action_min else float(np.min(np.asarray(chunk_action_min)))
            raw_max = float(np.max(np.asarray(chunk_raw_action_max))) if chunk_raw_action_max else float(np.max(np.asarray(chunk_action_max)))
            action_stats = "min={:.6f}, max={:.6f}, mean={:.6f}".format(
                float(np.min(np.asarray(chunk_action_min))),
                float(np.max(np.asarray(chunk_action_max))),
                float(np.mean(np.asarray(chunk_action_mean))),
            )
        print(
            "action_chunk_history_debug: env_steps={}, history_updates={}, policy_calls={}, exec_horizon={}, chunk_horizon={}, temporal_ensemble={}, te_weight_mode={}, te_coeff={}, action_stats={}, raw_min={:.6f}, raw_max={:.6f}, clamp_hit_rate={:.6f}".format(
                chunk_env_steps,
                chunk_history_updates,
                chunk_policy_calls,
                action_exec_horizon,
                chunk_horizon,
                chunk_te_mode,
                chunk_te_weight_mode,
                chunk_te_coeff,
                action_stats,
                raw_min if chunk_action_min else 0.0,
                raw_max if chunk_action_min else 0.0,
                clamp_hit_rate if chunk_action_min else 0.0,
            )
        )
    profile_summary("{}:{}".format(bc_model_name, obj_id))

    return succ_rate, result_desc
    # return  obj_id, task.num_envs, task.successes.mean().cpu().numpy().item(),task.successes.sum().cpu().numpy().item()

