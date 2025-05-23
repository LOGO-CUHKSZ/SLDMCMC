# Sampling from Binary Quadratic Distributions via Stochastic Localization

This is the official repository for our ICML2025 paper, "Sampling from Binary Quadratic Distributions via Stochastic Localization".

---

## Based on DISCS Benchmark

Our code builds upon the **DISCS: A Benchmark for Discrete Sampling** framework. You can find the original DISCS repository and its detailed setup instructions at [https://github.com/google-research/discs](https://github.com/google-research/discs).

Please note that our work utilizes a more recent version of **JAX**. We've addressed several compatibility issues to ensure smooth operation with newer JAX versions. The specific environment and dependencies required for our code can be found in the `environment.yml` file within this repository.

---

## How to Run Experiments

After completing all necessary configurations, you can run our experiments from the main project folder.

To execute the **baseline DMCMC sampler**, run the `run_baselines.py` script. For example:

```bash
python run_baselines.py --model=mis --graph_type=er_density --dmcmc_name=gwg --cfg_str=r-0.05 --chain_length=10000 --device=0 --exp_des gwg_mis_er-0.05
```

Similarly, to run the SL sampling (which uses a DMCMC sampler for posterior estimation), use the `run_sl.py` script. For example, to run SL with GWG:
```bash
python run_sl.py --model=mis --graph_type=er_density --dmcmc_name=gwg --cfg_str=r-0.05 --chain_length=10000 --device=0 --exp_des sl-gwg_mis_er-0.05
```

## Acknowledgements
We extend our sincere gratitude to the developers of **[DISCS: A Benchmark for Discrete Sampling](https://github.com/google-research/discs)**. Their foundational work provided an invaluable platform for our research, enabling us to efficiently develop and evaluate our sampling algorithms.