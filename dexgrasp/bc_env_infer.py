import gc
import os
import os.path as osp
import numpy as np
import json
from glob import glob
from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task
from utils.process_marl import get_AgentIndex

from ActionDiffusion.bc.model.policy.lhm_policy import LitBCModel
from dexgrasp.utils.test_env import test_env
from utils.info_summary_print import save_results_summary

import torch
import json

THIS_DEXGRASP_DIR = osp.realpath(osp.dirname(__file__))
THIS_PROJECT_ROOT = osp.realpath(osp.join(THIS_DEXGRASP_DIR, ".."))


def env_flag(name, default="0"):
    return str(os.environ.get(name, default)).lower() in {"1", "true", "yes", "on"}


def assert_clean_runtime_paths():
    if osp.realpath(os.getcwd()) != THIS_DEXGRASP_DIR:
        raise RuntimeError("bc_env_infer.py must run from its clean worktree dexgrasp directory")


def create_env():
    if args.num_objs != -1:
        cfg['env']['num_objs'] = args.num_objs
    sim_params = parse_sim_params(args, cfg, cfg_train)
    set_seed(cfg_train.get("seed", -1), cfg_train.get("torch_deterministic", False))
    cfg['env']['env_mode'] = 'bc_env_infer'

    cfg["env"]["observationType"] = 'DexRep'

    task, env = parse_task(args, cfg, cfg_train, sim_params, agent_index)

    return task, env

def create_bc_model(base_path):
    from omegaconf import OmegaConf
    import os.path as osp

    bc_args = OmegaConf.load("{}/lhm_bc.yaml".format(osp.join(base_path, 'ActionDiffusion/bc/config')))
    env_args = OmegaConf.load("{}/shadow_hand_grasp_dexrep_ijrr.yaml".format(osp.join(base_path, 'dexgrasp/cfg')))
    if os.environ.get("DEXGRASP_POLICY_ACTOR_CRITIC"):
        bc_args.policy.actor_critic = os.environ["DEXGRASP_POLICY_ACTOR_CRITIC"]
    if os.environ.get("DEXGRASP_TEMPORAL_HISTORY"):
        bc_args.encoder.n_obs_steps = int(os.environ["DEXGRASP_TEMPORAL_HISTORY"])
    if os.environ.get("DEXGRASP_ACTION_CHUNK_HORIZON"):
        bc_args.encoder.action_chunk_horizon = int(os.environ["DEXGRASP_ACTION_CHUNK_HORIZON"])
    if os.environ.get("DEXGRASP_DIFFUSION_PREDICTION_TYPE"):
        bc_args.policy.diffusion_prediction_type = os.environ["DEXGRASP_DIFFUSION_PREDICTION_TYPE"]
    if os.environ.get("DEXGRASP_DIFFUSION_ARCH"):
        bc_args.policy.diffusion_arch = os.environ["DEXGRASP_DIFFUSION_ARCH"]
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS"):
        bc_args.policy.diffusion_num_train_timesteps = int(os.environ["DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS"])
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS"):
        bc_args.policy.diffusion_num_inference_steps = int(os.environ["DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS"])
    if os.environ.get("DEXGRASP_DIFFUSION_COND_DIM"):
        bc_args.policy.diffusion_cond_dim = int(os.environ["DEXGRASP_DIFFUSION_COND_DIM"])
    if os.environ.get("DEXGRASP_DIFFUSION_HIDDEN_DIM"):
        bc_args.policy.diffusion_hidden_dim = int(os.environ["DEXGRASP_DIFFUSION_HIDDEN_DIM"])
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_BLOCKS"):
        bc_args.policy.diffusion_num_blocks = int(os.environ["DEXGRASP_DIFFUSION_NUM_BLOCKS"])
    if os.environ.get("DEXGRASP_DIFFUSION_SCHEDULER"):
        bc_args.policy.diffusion_scheduler = os.environ["DEXGRASP_DIFFUSION_SCHEDULER"]
    if os.environ.get("DEXGRASP_DIFFUSION_BETA_SCHEDULE"):
        bc_args.policy.diffusion_beta_schedule = os.environ["DEXGRASP_DIFFUSION_BETA_SCHEDULE"]
    if os.environ.get("DEXGRASP_DIFFUSION_VARIANCE_TYPE"):
        bc_args.policy.diffusion_variance_type = os.environ["DEXGRASP_DIFFUSION_VARIANCE_TYPE"]
    if os.environ.get("DEXGRASP_DDIM_CLIP_SAMPLE"):
        bc_args.policy.ddim_clip_sample = env_flag("DEXGRASP_DDIM_CLIP_SAMPLE", "0")
    if os.environ.get("DEXGRASP_DDIM_SET_ALPHA_TO_ONE"):
        bc_args.policy.ddim_set_alpha_to_one = env_flag("DEXGRASP_DDIM_SET_ALPHA_TO_ONE", "1")
    if os.environ.get("DEXGRASP_DDIM_STEPS_OFFSET"):
        bc_args.policy.ddim_steps_offset = int(os.environ["DEXGRASP_DDIM_STEPS_OFFSET"])
    if os.environ.get("DEXGRASP_ACTION_NORMALIZER"):
        bc_args.policy.action_normalizer = os.environ["DEXGRASP_ACTION_NORMALIZER"]
    if os.environ.get("DEXGRASP_OBS_NORMALIZER"):
        bc_args.policy.obs_normalizer = os.environ["DEXGRASP_OBS_NORMALIZER"]
    if os.environ.get("DEXGRASP_TEMPORAL_COND_ENCODER"):
        bc_args.policy.temporal_cond_encoder = os.environ["DEXGRASP_TEMPORAL_COND_ENCODER"]
    if os.environ.get("DEXGRASP_TEMPORAL_COND_HIDDEN_DIM"):
        bc_args.policy.temporal_cond_hidden_dim = int(os.environ["DEXGRASP_TEMPORAL_COND_HIDDEN_DIM"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_NUM_LAYERS"):
        bc_args.policy.temporal_cond_num_layers = int(os.environ["DEXGRASP_TEMPORAL_COND_NUM_LAYERS"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_KERNEL_SIZE"):
        bc_args.policy.temporal_cond_kernel_size = int(os.environ["DEXGRASP_TEMPORAL_COND_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_DROPOUT"):
        bc_args.policy.temporal_cond_dropout = float(os.environ["DEXGRASP_TEMPORAL_COND_DROPOUT"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_POOL"):
        bc_args.policy.temporal_cond_pool = os.environ["DEXGRASP_TEMPORAL_COND_POOL"]
    if os.environ.get("DEXGRASP_UNET_DOWN_DIMS"):
        bc_args.policy.unet_down_dims = os.environ["DEXGRASP_UNET_DOWN_DIMS"]
    if os.environ.get("DEXGRASP_UNET_KERNEL_SIZE"):
        bc_args.policy.unet_kernel_size = int(os.environ["DEXGRASP_UNET_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_UNET_N_GROUPS"):
        bc_args.policy.unet_n_groups = int(os.environ["DEXGRASP_UNET_N_GROUPS"])
    if os.environ.get("DEXGRASP_UNET_COND_PREDICT_SCALE"):
        bc_args.policy.unet_cond_predict_scale = env_flag("DEXGRASP_UNET_COND_PREDICT_SCALE", "1")
    if os.environ.get("DEXGRASP_TRANSFORMER_N_LAYER"):
        bc_args.policy.transformer_n_layer = int(os.environ["DEXGRASP_TRANSFORMER_N_LAYER"])
    if os.environ.get("DEXGRASP_TRANSFORMER_N_HEAD"):
        bc_args.policy.transformer_n_head = int(os.environ["DEXGRASP_TRANSFORMER_N_HEAD"])
    if os.environ.get("DEXGRASP_TRANSFORMER_N_EMB"):
        bc_args.policy.transformer_n_emb = int(os.environ["DEXGRASP_TRANSFORMER_N_EMB"])
    if os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_EMB"):
        bc_args.policy.transformer_p_drop_emb = float(os.environ["DEXGRASP_TRANSFORMER_P_DROP_EMB"])
    if os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_ATTN"):
        bc_args.policy.transformer_p_drop_attn = float(os.environ["DEXGRASP_TRANSFORMER_P_DROP_ATTN"])
    if os.environ.get("DEXGRASP_TRANSFORMER_CAUSAL_ATTN"):
        bc_args.policy.transformer_causal_attn = env_flag("DEXGRASP_TRANSFORMER_CAUSAL_ATTN", "1")
    if os.environ.get("DEXGRASP_TRANSFORMER_TIME_AS_COND"):
        bc_args.policy.transformer_time_as_cond = env_flag("DEXGRASP_TRANSFORMER_TIME_AS_COND", "1")
    if os.environ.get("DEXGRASP_TRANSFORMER_N_COND_LAYERS"):
        bc_args.policy.transformer_n_cond_layers = int(os.environ["DEXGRASP_TRANSFORMER_N_COND_LAYERS"])
    if os.environ.get("DEXGRASP_ACTION_GROUP_WEIGHTS"):
        bc_args.policy.action_group_weights = os.environ["DEXGRASP_ACTION_GROUP_WEIGHTS"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"):
        bc_args.policy.early_offset_weight_mode = os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"):
        bc_args.policy.early_offset_weight_coeff = float(os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"])
    bc_model_name = bc_args.policy.actor_critic

    if bc_model_name=='ActorCriticPNG':
        env_args.env.obs_dim.pop('dexrep_sensor')
        env_args.env.obs_dim.pop('dexrep_pnl')

    elif bc_model_name in {
        'ActorCriticDexRep',
        'ActorCriticDexRepTemporal',
        'ActorCriticDexRepTemporalTCN',
        'ActorCriticDexRepTemporalActionChunk',
        'DexRepDiffusionChunkPolicy',
    }:
        env_args.env.obs_dim.pop('pnG')

    bc_model = LitBCModel(bc_args, env_args.env)
    bc_model = bc_model.to(args.rl_device)
    bc_args.policy.checkpoints = osp.join(base_path, bc_args.policy.checkpoints.split('DexRep_Isaac_ijrr/')[-1])
    if os.environ.get("DEXGRASP_POLICY_CKPT"):
        bc_args.policy.checkpoints = os.environ["DEXGRASP_POLICY_CKPT"]
    ckpt = torch.load(bc_args.policy.checkpoints, map_location=torch.device(args.rl_device))
    state_dict = ckpt['state_dict']
    base_state = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
    if not base_state:
        raise RuntimeError("checkpoint has no model.* state: {}".format(bc_args.policy.checkpoints))
    bc_model.model.load_state_dict(base_state, strict=True)
    loaded_ema = False
    if env_flag("DEXGRASP_EVAL_USE_EMA", "0"):
        ema_state = {k[len("ema_model."):]: v for k, v in state_dict.items() if k.startswith("ema_model.")}
        if not ema_state:
            raise RuntimeError("DEXGRASP_EVAL_USE_EMA=1 but checkpoint has no ema_model.* state: {}".format(bc_args.policy.checkpoints))
        bc_model.model.load_state_dict(ema_state, strict=True)
        loaded_ema = True
    print("checkpoint_load path={} eval_use_ema={} model_keys={} ema_keys={}".format(
        bc_args.policy.checkpoints,
        loaded_ema,
        len(base_state),
        len([k for k in state_dict if k.startswith("ema_model.")]),
    ))
	
    snapshot_names = os.path.basename(bc_args.policy.checkpoints).split('.')[0]+'_'+bc_args.policy.checkpoints.split('/')[-2]
    bc_info_name= cfg['env']['obj_type']+'_'+snapshot_names #+'_'bc_model_name

    return bc_model, bc_model_name, bc_info_name

def run(mode='seen'):
    base_path = '../'
    if mode=='seen' or 'one':
        obj_id_list =cfg['env']['seen_object_code_dict']
    else:
        obj_id_list =cfg['env']['unseen_object_code_dict']

    bc_model, bc_model_name, bc_info_name = create_bc_model(base_path)
    bc_info_name=bc_info_name+'_'+'test_num{}'.format(cfg['env']['test_num'])
    if os.environ.get("DEXGRASP_RESULT_SUFFIX"):
        bc_info_name = bc_info_name + '_' + os.environ["DEXGRASP_RESULT_SUFFIX"]
    cfg['env']['bc_model_name'] = bc_model_name

    results = {'total_succ_rates':[],'dataset_name':mode,'detail':[]}
    print('bc info: {}'.format(bc_info_name))
    batch_size = cfg['env']['infer_batch_size']
    num_full_batches = len(obj_id_list) // batch_size
    for i in range(0, num_full_batches * batch_size, batch_size):
        batch = obj_id_list[i:i + batch_size]
        processed_batch = [obj_id[:-4] if obj_id.endswith('.npy') else obj_id for obj_id in batch]
        cfg['env']['object_code_dict'] = processed_batch
        obj_glob_feat = None
        task, env = create_env()

        succ_rate, result_desc = test_env(args, task, env, bc_model, bc_model_name, processed_batch[-1], obj_glob_feat)
        results['total_succ_rates'].append(succ_rate)
        results['detail'].append([result_desc])
        env.task.clean_sim()
        del task,env
        gc.collect()

    save_results_summary(results,filename=bc_info_name, to_yaml=True)
    print('---------------------finish {}--------------------------\n'.format(bc_info_name))


if __name__ == '__main__':
    assert_clean_runtime_paths()
    args = get_args()
    cfg, cfg_train, logdir = load_cfg(args)
    agent_index = get_AgentIndex(cfg)

    if os.environ.get("DEXGRASP_EVAL_DATA_DIR"):
        cfg['trajs_path']['train'] = os.environ["DEXGRASP_EVAL_DATA_DIR"]
        cfg['trajs_path']['valid'] = os.environ["DEXGRASP_EVAL_DATA_DIR"]

    if cfg['env']['obj_type'] == 'seen':
        info = np.load('./train_file_names.npy', allow_pickle=True).item()
        cfg['env']['seen_object_code_dict'] = info['train_obj_num_1h']
    elif cfg['env']['obj_type'] == 'one':
        cfg['env']['seen_object_code_dict'] = ['core-bottle-a02a1255256fbe01c9292f26f73f6538']
        cfg['env']['infer_batch_size'] = 1

    if os.environ.get("DEXGRASP_EVAL_OBJECTS"):
        cfg['env']['seen_object_code_dict'] = [
            code.strip()
            for code in os.environ["DEXGRASP_EVAL_OBJECTS"].split(",")
            if code.strip()
        ]
        cfg['env']['obj_type'] = os.environ.get("DEXGRASP_OBJ_TYPE", "seen")
    if os.environ.get("DEXGRASP_INFER_BATCH_SIZE"):
        cfg['env']['infer_batch_size'] = int(os.environ["DEXGRASP_INFER_BATCH_SIZE"])

    run(mode=cfg['env']['obj_type'])
