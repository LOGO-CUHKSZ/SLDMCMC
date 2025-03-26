import argparse
import yaml
import os
import subprocess


def run_best(args):
    if args.graph_type is None:
        args.graph_type = "default_value"
    exp_config = "./discs/common/configs.py" if args.graph_type == "default_value" else f"./discs/experiment/configs/{args.model}/{args.graph_type}.py"
    if args.model == "text_infilling":
        exp_config = "./discs/experiment/configs/lm_experiment.py"
    with open("best_params.yaml", "r", encoding='utf-8') as yaml_file:
        best_params = yaml.safe_load(yaml_file)[args.dmcmc_name]
        if args.cfg_str:
            best_param = best_params['-'.join([args.model, args.graph_type, args.cfg_str])]
        else:
            best_param = best_params['-'.join([args.model, args.graph_type])]
    
    if args.K:
        best_param['K'] = args.K
    if args.sigma:
        best_param['sigma'] = args.sigma
    if args.algorithm_name:
        best_param['algorithm_name'] = args.algorithm_name
        if args.algorithm_name == 'classic':
            best_param['T'] = 100

    model_config = f"discs/models/configs/{args.model}_config.py"
    sampler_config = "discs/samplers/configs/sl_config.py"
    config = exp_config
    run_local = True
    graph_type = args.graph_type
    dmcmc_name = args.dmcmc_name
    cfg_str = args.cfg_str if args.cfg_str else ""
    chain_length = args.chain_length

    python_cmd = 'discs/experiment/main_sampling.py --exp_des={}_{} --use_wandb={} --test_time={} --log_every_steps=1 --model_config={} --sampler_config={} --config={} --run_local={} --graph_type={} --dmcmc_name={} --cfg_str={} --chain_length={} '.format(args.dmcmc_name, args.exp_des, args.use_wandb, args.test_time, model_config, sampler_config,exp_config,run_local,graph_type,dmcmc_name,cfg_str,chain_length)
    cmds = python_cmd.split()
    for key, val in best_param.items():
        cmds.append('--{}={}'.format(key, val))
    cmds = ['python'] + cmds
    env = os.environ.copy()
    if isinstance(args.device, list):
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, args.device))
    else:
        env['CUDA_VISIBLE_DEVICES'] = str(args.device)
    subprocess.run(cmds, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0, nargs='+',
                        help='GPU device(s) to use, can be single value or list')
    parser.add_argument('--use_wandb', type=str, default='False')
    parser.add_argument('--model', type=str, help='Model name')
    parser.add_argument('--graph_type', type=str, default=None, help='graph type name')
    parser.add_argument('--dmcmc_name', type=str, default='path_auxiliary', help='dmcmc name')
    parser.add_argument('--cfg_str', type=str, default=None, help='Configuration string')
    parser.add_argument('--chain_length', type=int, default=10000)
    parser.add_argument('--test_time', type=str, default='False')
    parser.add_argument('--exp_des', type=str, default=None, help='Experiment description')

    # change params for ablation
    # K, mcmc_step_decay_rate, sigma, algorithm_name
    parser.add_argument('--K', type=int, default=None)
    parser.add_argument('--sigma', type=float, default=None)
    parser.add_argument('--algorithm_name', type=str, default=None)

    args = parser.parse_args()
    args.model='maxcut'
    args.graph_type='er'
    args.dmcmc_name='dmala'
    args.cfg_str='r-er-0.15-n-1024-1100'
    run_best(args)