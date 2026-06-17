import gc
import os
import os.path as osp
import numpy as np
from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task
from utils.process_marl import get_AgentIndex

from ActionDiffusion.bc.model.policy.lhm_policy import LitBCModel
from dexgrasp.utils.test_env import test_env
from utils.info_summary_print import save_results_summary

import torch

THIS_DEXGRASP_DIR = osp.realpath(osp.dirname(__file__))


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
    if os.environ.get("DEXGRASP_TCN_DROPOUT"):
        bc_args.encoder.tcn_dropout = float(os.environ["DEXGRASP_TCN_DROPOUT"])
    if os.environ.get("DEXGRASP_TCN_KERNEL_SIZE"):
        bc_args.encoder.tcn_kernel_size = int(os.environ["DEXGRASP_TCN_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_TCN_DILATIONS"):
        bc_args.encoder.tcn_dilations = [
            int(value.strip())
            for value in os.environ["DEXGRASP_TCN_DILATIONS"].split(",")
            if value.strip()
        ]
    bc_model_name = bc_args.policy.actor_critic

    if bc_model_name=='ActorCriticPNG':
        env_args.env.obs_dim.pop('dexrep_sensor')
        env_args.env.obs_dim.pop('dexrep_pnl')

    elif bc_model_name in {
        'ActorCriticDexRep',
        'ActorCriticDexRepTemporal',
        'ActorCriticDexRepTemporalTCN',
    }:
        env_args.env.obs_dim.pop('pnG')
    else:
        raise ValueError("unsupported BC actor_critic: {}".format(bc_model_name))

    bc_model = LitBCModel(bc_args, env_args.env)
    bc_model = bc_model.to(args.rl_device)
    bc_args.policy.checkpoints = osp.join(base_path, bc_args.policy.checkpoints.split('DexRep_Isaac_ijrr/')[-1])
    if os.environ.get("DEXGRASP_POLICY_CKPT"):
        bc_args.policy.checkpoints = os.environ["DEXGRASP_POLICY_CKPT"]
    ckpt = torch.load(bc_args.policy.checkpoints, map_location=torch.device(args.rl_device))
    bc_model.load_state_dict(ckpt['state_dict'])
    print("checkpoint_load path={} actor_critic={}".format(bc_args.policy.checkpoints, bc_model_name))
	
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
    if os.environ.get("DEXGRASP_TEST_NUM"):
        cfg['env']['test_num'] = int(os.environ["DEXGRASP_TEST_NUM"])

    run(mode=cfg['env']['obj_type'])
