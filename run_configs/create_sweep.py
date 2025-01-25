import argparse
import yaml
import os

def create_sweep_yaml(args):
    if args.graph_type is None:
        args.graph_type = "default_value"
    exp_config = "./discs/common/configs.py" if args.graph_type == "default_value" else f"./discs/experiment/configs/{args.model}/{args.graph_type}.py"
    if args.model == "text_infilling":
       exp_config = "./discs/experiment/configs/lm_experiment.py"


    sweep_config = {
        'name': f'{args.model}_{args.graph_type}_{args.cfg_str}_{args.dmcmc_name}_chainlength_{args.chain_length}',
        'project': 'sldmcmc',
        'program': 'discs/experiment/main_sampling.py',
        'method': 'bayes',
        'metric': {
            'name': 'Final best ratio',
            'goal': 'maximize'
        },
         'parameters': {
            'epsilon': {
                'distribution': 'log_uniform_values',
                'min': 1e-4,
                'max': 1e-1
            },
            'epsilon_end': {
                'distribution': 'log_uniform_values',
                'min': 1e-4,
                'max': 1e-1
            },
            'K': {
                'values': [256, 512, 1024]
            },
            'min_mcmc_steps': {
                'values': [2, 4, 6, 8, 16, 32]
            },
            'mcmc_step_decay_rate': {
                'distribution': 'log_uniform_values',
                'min': 1e-4,
                'max': 1e-1,
            },
            'mcmc_sample_ratio': {
                'distribution': 'q_uniform',
                'min': 0.1,
                'max': 1,
                'q': 0.1
            },
            'sigma': {
                'values': [1, 2, 4, 6, 8, 10, 15, 20]
            },
            
            # fixed parameters
            'use_wandb':{
                 'value': True
            },
            'model_config':{
                 'value': f"discs/models/configs/{args.model}_config.py"
            },
            'sampler_config':{
                 'value': "discs/samplers/configs/sl_config.py"
            },
            'config':{
                 'value': exp_config
            },
            'run_local':{
                 'value': True
            },
    
            'graph_type':{
                 'value': args.graph_type
            },
            'dmcmc_name':{
                 'value': args.dmcmc_name
            },
            'cfg_str': {
                'value': args.cfg_str if args.cfg_str else ""
            },
            'chain_length': {
                'value': args.chain_length
            }
        }
    }

    base_dir = f"./wandb_configs/{args.dmcmc_name}/{args.model}"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    if args.graph_type is None:
        output_file = os.path.join(base_dir, f'sweep_chainlen-{args.chain_length}.yaml')
    else:
        graph_type_dir = os.path.join(base_dir, args.graph_type)
        if not os.path.exists(graph_type_dir):
            os.makedirs(graph_type_dir)
        if args.cfg_str is None:
            output_file = os.path.join(graph_type_dir, f'sweep_chainlen-{args.chain_length}.yaml')
        else:
            cfg_dir = os.path.join(graph_type_dir, args.cfg_str)
            if not os.path.exists(cfg_dir):
                os.makedirs(cfg_dir)
            output_file = os.path.join(cfg_dir, f'sweep_chainlen-{args.chain_length}.yaml')
    with open(output_file, 'w') as file:
        yaml.dump(sweep_config, file, default_flow_style=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate sweep.yaml for wandb sweep.')
    parser.add_argument('--model', type=str, required=True, help='Model name')
    parser.add_argument('--graph_type', type=str, default=None, help='graph type name')
    parser.add_argument('--dmcmc_name', type=str, default='path_auxiliary', help='dmcmc name')
    parser.add_argument('--cfg_str', type=str, default=None, help='Configuration string')
    parser.add_argument('--chain_length', type=int, default=10000)

    args = parser.parse_args()
    create_sweep_yaml(args)