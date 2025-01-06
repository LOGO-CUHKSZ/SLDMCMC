#!/bin/bash
if [ -z "$model" ]; then
    echo "Error: model parameter is required"
    echo "Usage: model=<model_name> sampler=<sampler_name> $0"
    exit 1
fi

if [ -z "$sampler" ]; then
    echo "Error: sampler parameter is required"
    echo "Usage: model=<model_name> sampler=<sampler_name> $0"
    exit 1
fi

default="default_value"
graph_type=${graph_type:-$default}
echo "$model"
echo "$sampler"
echo "$graph_type"


if [ "$graph_type" == "$default" ]
then
    exp_config="discs/common/configs.py"
else
    exp_config="discs/experiment/configs/${model?}/${graph_type:-$default}.py"  
fi
if [ "$model" == "text_infilling" ]  
then
    exp_config="./discs/experiment/configs/lm_experiment.py"
fi

echo "Arguments passed to sh: $*"
echo "Arguments passed to sh: $@"

python -m discs.experiment.main_sampling \
    --model_config="discs/models/configs/${model}_config.py" \
    --sampler_config="discs/samplers/configs/${sampler}_config.py" \
    --config="$exp_config" \
    --run_local=true \
    --graph_type="$graph_type" \
    "$@"