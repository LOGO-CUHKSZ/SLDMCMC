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
    model_config = f"discs/models/configs/{args.model}_config.py"
    sampler_config = f"discs/samplers/configs/{args.dmcmc_name}_config.py"
    config = exp_config
    run_local = True
    graph_type = args.graph_type
    cfg_str = args.cfg_str if args.cfg_str else ""
    chain_length = args.chain_length

    python_cmd = 'discs/experiment/main_sampling.py --exp_des={}_{} --use_wandb={} --test_time={} --log_every_steps=1 --model_config={} --sampler_config={} --config={} --run_local={} --graph_type={} --cfg_str={} --chain_length={} '.format(
        args.dmcmc_name, args.exp_des, args.use_wandb, args.test_time, 
        model_config, sampler_config, exp_config, run_local, graph_type, cfg_str, chain_length)
    cmds = python_cmd.split()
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
                      help='GPU device(s) to use, can be single value or list (e.g., --device 0 or --device 0 1)')
    parser.add_argument('--use_wandb', type=str, default='False')
    parser.add_argument('--model', type=str, help='Model name')
    parser.add_argument('--graph_type', type=str, default=None, help='graph type name')
    parser.add_argument('--dmcmc_name', type=str, default='path_auxiliary', help='dmcmc name')
    parser.add_argument('--cfg_str', type=str, default=None, help='Configuration string')
    parser.add_argument('--test_time', type=str, default='False')
    parser.add_argument('--chain_length', type=int, default=10000)
    parser.add_argument('--exp_des', type=str, default=None, help='Experiment description')

    args = parser.parse_args()
    # # #for testing
    # args.model='mis'
    # args.graph_type='er_density'
    # args.dmcmc_name='dmala'
    # args.cfg_str='r-0.05'
    run_best(args)