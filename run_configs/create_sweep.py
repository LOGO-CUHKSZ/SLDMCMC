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
        'name': f'{args.model}_{args.graph_type}_{args.cfg_str}_{args.dmcmc_name}_with_init',
        'project': 'sldmcmc',
        'program': 'discs/experiment/main_sampling.py',
        'method': 'bayes',
        'metric': {
            'name': 'Final best ratio',
            'goal': 'maximize'
        },
         'parameters': {
            'epsilon': {
                'distribution': 'q_uniform',
                'min': 1e-2,
                'max': 3e-1,
                'q': 1e-2 
            },
            'epsilon_end': {
                'distribution': 'uniform',
                'min': 1e-4,
                'max': 1e-1,
            },

            'init_y_ratio': {
                'values': [.15, .2, .3, .4, .5]
            },
            'ula_steps': {
                'values': [32, 64, 128, 256]
            },
            'ula_step_asc_ratio': {
                'distribution': 'uniform',
                'min': 1e-4,
                'max': 1e-1,
            },
            'ula_est_mean_ratio': {
                'distribution': 'uniform',
                'min': 0.1,
                'max': 1,
            },


            'K': {
                'values': [256, 512, 1024]
            },
            'dmcmc_step_decay_rate': {
                'distribution': 'uniform',
                'min': 1e-4,
                'max': 1e-1,
            },
            'dmcmc_est_mean_ratio': {
                'distribution': 'uniform',
                'min': 0.1,
                'max': 1,
            },

            'sigma': {
                'values': [1,3,5,7,10]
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
            }
        }
    }

    base_dir = f"./wandb_configs_with_init/{args.dmcmc_name}/{args.model}"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    if args.graph_type is None:
        output_file = os.path.join(base_dir, 'sweep.yaml')
    else:
        graph_type_dir = os.path.join(base_dir, args.graph_type)
        if not os.path.exists(graph_type_dir):
            os.makedirs(graph_type_dir)
        if args.cfg_str is None:
            output_file = os.path.join(graph_type_dir, 'sweep.yaml')
        else:
            cfg_dir = os.path.join(graph_type_dir, args.cfg_str)
            if not os.path.exists(cfg_dir):
                os.makedirs(cfg_dir)
            output_file = os.path.join(cfg_dir, 'sweep.yaml')
    with open(output_file, 'w') as file:
        yaml.dump(sweep_config, file, default_flow_style=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate sweep.yaml for wandb sweep.')
    parser.add_argument('--model', type=str, required=True, help='Model name')
    parser.add_argument('--graph_type', type=str, default=None, help='graph type name')
    parser.add_argument('--dmcmc_name', type=str, default='path_auxiliary', help='dmcmc name')
    parser.add_argument('--cfg_str', type=str, default=None, help='Configuration string')

    args = parser.parse_args()
    create_sweep_yaml(args)