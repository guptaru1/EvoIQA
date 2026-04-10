import os
import sys
import math
import pickle
import shutil
import logging
import datetime
import warnings
warnings.simplefilter("ignore")
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import torch
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from eLexicase.inductive_programming_ds import IPRegRDS, IPRegIDS
from eLexicase.genetic_algorithm import GeneticAlgorithm as GA
from eLexicase.genetic_algorithm_ps import GeneticAlgorithm as GAps
from gpol.operators.initializers import rhh, prm_grow
from gpol.operators.selectors import SOSelectors, MOSelectors
from gpol.operators.variators import prm_subtree_mtn, swap_xo, prm_sam_gsm
from gpol.utils.utils import train_test_split, scale_from_Xy, mse_clamp, r2
from gpol.utils.inductive_programming import function_map

#Use GPU if available
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    else:
        raise ArgumentParser.ArgumentTypeError("Boolean value expected.")
    
class GP_MODEL:
    def __init__(self):
        # Parse command-line arguments
        parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
        parser.add_argument("-p", "--problem", default="concrete_compressive_strength")
        parser.add_argument("-r", "--run", default=0, type=int)
        parser.add_argument("-f", "--fitness", default="r2")
        parser.add_argument("-n", "--normalization", default=None, type=str)
        parser.add_argument("-e", "--elitism", default=True, type=str2bool)
        parser.add_argument("-s", "--selector", default="tourney")
        parser.add_argument("-t", "--tournament_size", default=0.1, type=float)
        parser.add_argument("-b", "--batch_size", default=0.25, type=float)
        parser.add_argument("-m", "--mutation", default=0.3, type=float)
        parser.add_argument("-l", "--max_len", default=64, type=int)
        parser.add_argument("-c", "--particularity", default=20, type=float)
        parser.add_argument("-d", "--ds", default=0.1, type=float)
        parser.add_argument("-i", "--ids", default=True, type=str2bool)
        self.args = vars(parser.parse_args())

        # Device setup
        self.device = 'cpu'

        # Choose scaler
        #Dont need normalization in our code
        # if self.args["normalization"] in ["STD", "01"]:
        #     self.scaler_f = StandardScaler if self.args["normalization"] == "STD" else MinMaxScaler
        # else:
        #     self.scaler_f = None

        # Pop size and generations
        self.pop_size = 200
        self.n_iter = 20

        # Set up logging folder
        self.path_dir = self.setup_logging()

    def setup_logging(self):
        """Set up folder, logger, and file paths."""
        args = self.args
        selector_hp = ""
        if args["selector"] == "tourney":
            selector_hp = f"-{args['tournament_size']}"
        elif args["selector"] == "da_lex":
            selector_hp = f"-{args['tournament_size']}-{args['particularity']}"
        elif "batch" in args["selector"]:
            selector_hp = f"-{args['tournament_size']}-{args['batch_size']}"

        folder = f"Log-Selection/{args['problem'].replace('-', '_')}-{args['fitness']}-{args['selector']}{selector_hp}"
        file = f"{args['run']}_{args['max_len']}_{args['mutation']:.2f}-{args['ids']}_{args['ds']:.2f}"
        path_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), folder, file)

        if not os.path.exists(path_dir):
            os.makedirs(path_dir)

        time_id = datetime.datetime.now().strftime("%Y_%H_%M_%S")
        run_time = f"{args['run']}_{time_id}"

        logging.basicConfig(
            filename=os.path.join(path_dir, f"log_run_{run_time}.txt"),
            level=logging.DEBUG,
            format='%(name)s,%(message)s'
        )

        # Copy script to log folder
        shutil.copy(
            os.path.join(os.path.dirname(os.path.realpath(__file__)), os.path.basename(__file__)),
            os.path.join(path_dir, os.path.basename(__file__))
        )

        self.run_time = run_time
        return path_dir

    def ga_params(self):
        """Define GA search and parameters."""
        args = self.args
        sspace = {
            "max_init_depth": 5,
            "max_tree_len": args["max_len"],
            "constant_set": torch.arange(start=-1, end=1, step=0.1, device=self.device)[:, None],
            "function_set": [function_map["add"], function_map["sub"], function_map["mul"], function_map["divaq2"]],
        }

        ga_pars = {
            "pop_size": self.pop_size,
            "initializer": rhh,
            "p_m": args["mutation"],
            "p_c": 1.0 - args["mutation"],
            "mutator": prm_subtree_mtn(prm_grow(sspace)),
            "crossover": swap_xo,
            "elitism": args["elitism"],
            "reproduction": True,
        }

        return sspace, ga_pars

    def load_data(self):
        """Load extracted feature dataset"""
        args = self.args
       
        X, y = 

        indices_train, indices_test = train_test_split(
            X, y, p_test=0.3, shuffle=True, indices_only=True, seed=args["run"]
        )

        if self.scaler_f:
            X, y, indices_train, indices_test = scale_from_Xy(self.scaler_f, X, y, indices_train, indices_test, self.device)
        else:
            X, y = torch.tensor(X).float().to(self.device), torch.tensor(y).float().to(self.device)

        return X, y, indices_train, indices_test

    def train_gp_model(self):
        """Train the GP model."""
        args = self.args
        X, y, indices_train, indices_test = self.load_data()
        sspace, ga_pars = self.ga_params()

        COVERAGE = 0.2
        sspace["n_dims"] = X.shape[1]
        sspace["p_constants"] = 0.1

        sa_nh_size = math.ceil(self.pop_size * 0.2)
        sa_ms_ub = y[indices_train].std() * 0.5
        sa_bounds = (0, 1) if args["normalization"] == "01" else None
        sa_gsm = prm_sam_gsm(sa_ms_ub, sa_nh_size, bounds=sa_bounds)

        agg = "r2" if args["fitness"] == "r2" else "mean"
        min_ = False if args["fitness"] == "r2" else True

        ga_pars["selector"] = {
            "elex": SOSelectors.create_elexicase(),
            "tourney": SOSelectors.create_tournament(pressure=args["tournament_size"]),
            "pareto_tourney": MOSelectors.create_pareto_tournament(pressure=args["tournament_size"],
                               objective1_min=min_, objective2_min=True),
            "batch_elex": SOSelectors.create_batch_elexicase(
                pressure_pop=args["tournament_size"], batch_cases_prop=args["batch_size"],
                aggregation=agg, e_plus_lambda=True),
            "batch_tourney": SOSelectors.create_batch_tournament(
                pressure_pop=args["tournament_size"], batch_cases_prop=args["batch_size"],
                aggregation=agg, shuffle=True),
            "da_lex": SOSelectors.create_da_lexicase(
                pressure_pop=args["tournament_size"], std=args["particularity"]),
            "roulette": SOSelectors.roulette_wheel
        }[args["selector"]]

        if args["ids"]:
            pi = IPRegIDS(sspace, args["fitness"], X, y, indices_train, indices_test,
                          sam=sa_gsm, coverage_th=COVERAGE, downsample_rate=args["ds"])
        else:
            pi = IPRegRDS(sspace, args["fitness"], X, y, indices_train, indices_test,
                          sam=sa_gsm, coverage_th=COVERAGE, downsample_rate=args["ds"])

        if args["selector"] in ["batch_tourney", "pareto_tourney"]:
            isa = GAps(pi=pi, **ga_pars, seed=args["run"])
        else:
            isa = GA(pi=pi, **ga_pars, seed=args["run"])

        print(f"\n\n Solving {args['problem']} with {isa.__name__}")
        isa.solve(n_iter=self.n_iter, verbose=2, log=4)
        print(f"Best solution {isa.__name__}:", isa.best_sol.repr_)

        with open(os.path.join(self.path_dir, f'pop_{isa.__name__}_{self.run_time}.pickle'), 'wb') as handle:
            pickle.dump(isa.pop, handle)
