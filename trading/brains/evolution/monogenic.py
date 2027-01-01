### Evolve a single lineage

import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from time import time

import matplotlib.pyplot as plt
import numpy as np
from rich import print
from tqdm import tqdm

import trading.model_tools as mt
from trading.backtesting.algorithm_optim import BayesianOptimizer
from trading.backtesting.backtesting import VectorizedBacktest
from trading.brains.evolution.genetics.algorithm_builder import generate_genome
from trading.brains.evolution.genetics.tools import ast_to_function, unparsify

import faulthandler

faulthandler.enable()

###
EPOCHS = 10000
WORKERS = int(os.getenv("MONOGENIC_WORKERS", os.cpu_count() or 1))

VB_CONFIG = {
    "instance_name": "Monogenic",
    "initial_capital": 1,
    "slippage_pct": 0.0,
    "commission_fixed": 0.0,
    "leverage": 1.0
}

DATA_CONFIG = {
    "symbol": "SOL-USDT",
    "days": 365,
    "interval": "5m",
    "age_days": 0,
    "data_source": "binance",
    "cache_expiry_hours": 999,
    "verbose": False
}

BO_CONFIG = {
    "metric": (
        "np.tanh((Sharpe_Ratio + Sortino_Ratio + Calmar_Ratio) / 3) "
        "- 0.5 * abs(Max_Drawdown) "
        "- 0.25 * (1 - max(R2, 0)) "
        "- 0.5 * max(0, 1 - min(Total_Trades, 100) / 100)"
    ),
    "n_trials": 3,
    "direction": "maximize",
    "callbacks": [
        # lambda trial: print(f"Trial {trial.number} completed with metric {trial.metric}")
    ]
}

_WORKER_VB = None


def _init_worker(vb_config, data_config):
    global _WORKER_VB
    vb = VectorizedBacktest(**vb_config)
    vb.fetch_data(**data_config)
    _WORKER_VB = vb


def _evaluate_genome_task(task):
    genome_index, ast_str, param_space, n_trials = task
    import ast

    from trading.brains.evolution.genetics.tools import ast_to_function

    ast_node = ast.parse(ast_str, mode="exec")
    strategy_func = ast_to_function(ast_node.body[0])

    bo = BayesianOptimizer(
        metric=BO_CONFIG["metric"],
        n_trials=n_trials,
        direction=BO_CONFIG["direction"],
        callbacks=BO_CONFIG["callbacks"],
    )
    bo.optimize(
        engine=_WORKER_VB,
        strategy_func=strategy_func,
        param_space=param_space,
        show_progress_bar=False,
    )
    return genome_index, bo.get_best_params(), bo.get_best_metric()


def evaluate_genome(genome, vb, bo):
    bo.optimize(
        engine=vb,
        strategy_func=genome.get_compiled_function(),
        param_space=genome.param_space,
        show_progress_bar=False
    )
    best_params = bo.get_best_params()
    best_metric = bo.get_best_metric()
    genome.set_best(best_params, best_metric)
    return best_params, best_metric


def build_lineage(epochs):
    founder = generate_genome(
        num_indicators=2,
        num_logic=2,
        allow_logic_composition=False
    )  # the founder is very simple

    tasks = []
    previous_genome = founder
    for epoch in range(epochs):
        try:
            tasks.append(
                (
                    epoch,
                    unparsify(previous_genome.get_ast()),
                    previous_genome.get_param_space(),
                    BO_CONFIG["n_trials"],
                )
            )
            previous_genome = previous_genome.mutate()
        except Exception as e:
            print(e)
    return tasks


def main():
    start_time = time()

    mt.fetch_data(**DATA_CONFIG)
    tasks = build_lineage(EPOCHS)
    print(f"Generated {len(tasks)} genomes in {time() - start_time:.1f}s; using {WORKERS} workers")

    metrics = [np.nan] * EPOCHS
    results = {}

    with ProcessPoolExecutor(
        max_workers=WORKERS,
        initializer=_init_worker,
        initargs=(VB_CONFIG, DATA_CONFIG),
    ) as executor:
        futures = {
            executor.submit(_evaluate_genome_task, task): task[0] for task in tasks
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Epoch"):
            genome_index = futures[future]
            try:
                _, params, metric = future.result()
                metrics[genome_index] = metric
                results[genome_index] = (params, metric)
            except Exception as e:
                print(f"Genome {genome_index} failed: {e}")

    elapsed = time() - start_time
    valid = [
        (i, params, metric)
        for i, (params, metric) in results.items()
        if metric is not None and np.isfinite(metric)
    ]
    if valid:
        best_idx, best_params, best_metric = max(valid, key=lambda x: x[2])
        print(f"\nBest epoch: {best_idx} | metric={best_metric:.6f}")
        print(f"Best params: {best_params}")
        print(f"Best strategy:\n{tasks[best_idx][1]}")
        with open("/tmp/opencode/monogenic_5m_best.txt", "w") as f:
            f.write(f"epoch={best_idx}\nmetric={best_metric}\nparams={best_params}\n\n{tasks[best_idx][1]}\n")
    print(f"Finished {len(tasks)} epochs in {elapsed:.1f}s")

    with open("/tmp/opencode/monogenic_5m_metrics.npy", "wb") as f:
        np.save(f, np.array(metrics, dtype=float))

    plt.plot(metrics)
    plt.savefig("/tmp/opencode/monogenic_5m_metrics.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
