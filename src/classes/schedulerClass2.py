from functools import reduce
import src.auxiliar as aux
import collections
import copy
import datetime
import gc
import itertools
import json
import math
import networkx as nx
import numpy as np
import os
import pandas as pd
import pickle
import platform
import psutil
import random
import time
import types
import tracemalloc
import csv
import sqlite3
import pygad

from colorama import init, Fore, Back, Style
from grave import plot_network
from grave.style import use_attributes
from google.protobuf import text_format
from IPython.display import display
from matplotlib import lines
from matplotlib import colors as mcolors
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from ortools.sat.python import cp_model
from pathlib import Path
from statistics import mean
from svgpath2mpl import parse_path
from svgpathtools import svg2paths
from typing import List, Tuple
from src.classes.StoreClass import StoreClass
from src.classes.GraphClass import GraphClass
from src import auxiliar as aux

init(convert=True)
matplotlib.use('TkAgg')

from src.classes.schedulerClass2_methods.add_BM_tasks_constraints import add_BM_tasks_constraints

from src.classes.schedulerClass2_methods.fb import print_quest
from src.classes.schedulerClass2_methods.fb import save_output

from src.classes.schedulerClass2_methods.Ts import update_Ts, change_Ts_holding, grid_speed

from src.classes.schedulerClass2_methods.validate.simulate import simulate_solution
from src.classes.schedulerClass2_methods.validate.solve_tasks import solve_tasks
from src.classes.schedulerClass2_methods.validate.refine import refine_schedule
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.validate.fix_schedule_ga import fix_schedule_ga
from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping

from src.classes.schedulerClass2_methods.pre_processing.paths.quick_schedule import quick_schedule
from src.classes.schedulerClass2_methods.pre_processing.paths.add_conditionated_quick import add_conditionated_quick
from src.classes.schedulerClass2_methods.pre_processing.paths.save_paths import save_all_paths
from src.classes.schedulerClass2_methods.pre_processing.paths.save_paths import path_pruning

from src.classes.schedulerClass2_methods.pre_processing.buffers.kbfba import kbfba

from src.classes.schedulerClass2_methods.cp.add_buffers_constraints import add_buffers_constraints
from src.classes.schedulerClass2_methods.cp.add_conditionated_constraints import add_conditionated_constraints
from src.classes.schedulerClass2_methods.cp.add_tasks_constraints import add_tasks_constraints
from src.classes.schedulerClass2_methods.cp.define_objective import define_objective
from src.classes.schedulerClass2_methods.cp.buffer_dynamics import weighted_objective
from src.classes.schedulerClass2_methods.cp.hint_from_last import hint_from_last
from src.classes.schedulerClass2_methods.cp.buffer_dynamics import drains_to_rem_tasks
from src.classes.schedulerClass2_methods.cp.parse_variables_n_save_domains import parse_variables_n_save_domains
from src.classes.schedulerClass2_methods.cp.parse_variables import parse_variables
from src.classes.schedulerClass2_methods.cp.reduce_domains import reduce_domains
from src.classes.schedulerClass2_methods.cp.save_domains import save_domains
from src.classes.schedulerClass2_methods.cp.solve import solve
from src.classes.schedulerClass2_methods.cp.do_feedback import do_feedback

from src.classes.schedulerClass2_methods.plot.get_sys_graph import get_sys_graph
from src.classes.schedulerClass2_methods.plot.plot_stores import plot_stores

from src.classes.schedulerClass2_methods.get_param import get_param

# HATCHES
# Confusing: '|-' == '+' ; '//\\\\' == '/\\/\\'
# ['\\', '|', '/', '-', '+', 'x']
# ['O', 'OO', 'o', 'oo', '.', '..',  '*', '**', '***']
# '*', '**', '***', '-*', '----**', '-***', '|*', '\\\\|//*', '|||*', '|***', '\*', '\\\\\\*',
# '..', '|.', '|||..', '|...', '-.', '---.', '-...', '\.', '\\\\\\.', '|||.',
# 'oo', '|o', '|ooo', '|o', '|||o', '|ooo', '-o', '---o', '-ooo', '\o', '\\\\\\o',
# 'O', 'OO', '|O', '|||O', '-O', '---O', '-OOO', '\\\\|//O', '\O', '\\\\\\O',
# 'ox', 'o+',
# '--', '----', '|', '|||', '\\\\|//', '//', '////', '\\\\', '\\\\\\\\', '|//', '|\\\\',
# '+', '++', '+++', 'x', 'xx', 'xxx'
hatches = ['*', '|', '..', '--', 'O', '+', '\\*', '//', '-.', 'x', 'o+', '***', '|||..', '---O', '+++', '\\\\|//', '|//.']


class Scheduler:  # Class to manage the scheduling algorithm.
    ## CONSTRUCTORS I MÈTODES DE GESTIO DE LA CLASSE
    def __init__(self, fac_name, order_name, parametrization_name=None, sess_name=None):  # Save the JSON files data to the class; generate the equivalent orders if required; check initial stock availability.
        # Set pandas display settings.
        pd.set_option('display.max_columns',
                      None)  # Set the number of rows to show when displaying a pandas dataframe ('None' = unlimited)
        pd.set_option('display.max_rows',
                      None)  # Set the number of rows to show when displaying a pandas dataframe ('None' = unlimited)
        pd.set_option('display.width',
                      None)  # Set the width to show when displaying a pandas dataframe ('None' = infinite)
        
        # Memory concerns.
        tracemalloc.start()  # Track memory usage.
        
        # Save origins.
        self.fac_name = fac_name
        self.order_name = order_name
        self.parametrization_name = parametrization_name
        self.session_name = sess_name if sess_name else f"{time.time()}_{fac_name}_{order_name}"

        # Load parametrization if provided.
        if self.parametrization_name:
            self.parametrization_data = json.load(open(os.path.join('Data', 'Parametrizations', self.parametrization_name + '.json')))
        else:
            self.parametrization_data = None

        # MAIN SETTINGS
        self.Ts = 600  # [s]
        self.Tss = get_param(self, 'Tss', [1800, 600, 300])  # Adaptive Ts candidates [s]; each a multiple of the next, so committed tasks map exactly (Ts.py).
        self.ts_rate_grid_flag = get_param(self, 'ts_rate_grid_flag', 0)  # 1: rates on a grid consistent across Ts (Ts.py: grid_speed, rate_step), so committed tasks split exactly on every finer Ts.
        self.ts_fine = min(self.Tss) if self.Tss else self.Ts  # Finest adaptive Ts; base of the rate grid (self.Tss is consumed during the run).
        self.adaptive_order = get_param(self, 'adaptive_order', 'coarse_first')  # Adaptive Ts (mode 6) group order: 'coarse_first' (large jobs first, default) or 'fine_first' (small jobs first; Ts switches then go fine -> coarse, where the re-expression of committed tasks is not exact).
        self.paths_limit = get_param(self, 'paths_limit', 50)  # Max number of paths per product.
        self.n_orders_chained = get_param(self, 'n_orders_chained', 2)  # Number of orders to chain in the automatic mode.

        # SECONDARY SETTINGS
        self.hih_sort = get_param(self, 'hih_sort', 'quantity')  # HIH job order: 'quantity' (then product) or 'product' (then quantity).
        self.ascending_q_bool = get_param(self, 'ascending_q_bool', True)  # Flag to sort the orders by ascending quantity.
        self.serve_stock_flag = get_param(self, 'serve_stock_flag', 0)  # Flag to enable the orders serving form the already available stock.
        self.empty_buffers_flag = get_param(self, 'empty_buffers_flag', 0)  # Flag to empty buffers before optimization.

        # USER SETTINGS.
        self.automatic_mode = get_param(self, 'automatic_mode', 6) # 0: manual; 1: loop (max_sim_num); 2: Ts test (self.Tss); 3: buffers from tasks; 4: increasing orders test; 5: orders chaining (fixed Ts); 6: orders chaining (adaptive Ts); 7: informed optimization (rigid tightening from case 0); 8: hinted optimization (warm-start hints from case 0); 9: HIH-hinted optimization (the HIH schedule hints one case-1 solve).
        self.default_Ts = get_param(self, 'default_Ts', 3600)  # Ts by which the speeds are introduced in the input JSON. [seconds] (Lines speed)
        self.quick_schedule_flag = get_param(self, 'quick_schedule_flag', 0) # Flag to enable quick method.
        self.paths_optimization_flag = get_param(self, 'paths_optimization_flag', 0) # Flag to enable final stores allocation.
        self.distribute_production = get_param(self, 'distribute_production', 1)  # Flag to enable the maximimum use of nodes (otherwise minimizing).
        self.n_allowed_lines = get_param(self, 'n_allowed_lines', 0)  # Parameter to adjust the degree of freedom for lines.
        self.removing_flag = get_param(self, 'removing_flag', 1)  # Flag to enable the removal of remaining stock in buffers.
        self.lot_streaming_from_S_bounds_flag = get_param(self, 'lot_streaming_from_S_bounds_flag', 1)  # Flag to enable lot streaming by products.
        self.same_P_jobs_batch_flag = get_param(self, 'same_P_jobs_batch_flag', 0)  # Flag to enable jobs batching.
        self.live_fix_flag = get_param(self, 'live_fix_flag', 0)  # Task refinement after every iteration of the incremental method (validate/refine.py).
        self.live_fix_max_passes = get_param(self, 'live_fix_max_passes', 10)  # Maximum refinement passes per iteration.
        self.live_fix_time_cap_s = get_param(self, 'live_fix_time_cap_s', 120)  # Time cap of the refinement per iteration [s].
        self.horizon_slack = get_param(self, 'horizon_slack', 5)  # Horizon slack eps_h [slots]: task times in [t^r, t^d - eps_h] (Eqs. 3.9-3.10); 5 slots = 5*Ts of time (2.5 h at Ts 1800 s). An int, or {Ts: slots} per sampling time (Ts not listed: 5). Read through eps_h().
        self.live_fix_log = []  # One entry per refined iteration (moves, buffer changes, makespan before/after, time).
        self.Ts_update_log = []  # One entry per re-expression of the committed schedule on a new Ts (Ts.py).
        self.results_db = os.path.join('Data', 'Outputs', 'results.db')  # SQLite file receiving one 'solutions' row per solve.
        self.run_id = None  # Label of the run in the 'solutions' table (default: session name + start time).
        self.min_q_allowed = get_param(self, 'min_q_allowed', 0)  # Quantity threshold to exclude small orders.
        self.min_buff_q = get_param(self, 'min_buff_q', 10000)  # Buffers with a smaller capacity are left out of the shop graph (and of the lot-streaming bounds).
        self.lot_streaming_flag = get_param(self, 'lot_streaming_flag', 0)  # Flag to enable lot streaming by products.
        self.lot_quantity = get_param(self, 'lot_quantity', 5000)  # Quantity reference for jobs batching.
        self.informed_lot_streaming_flag = get_param(self, 'informed_lot_streaming_flag', 0)  # Flag to enable informed lot streaming per product according lines.
        self.blocking_tasks = get_param(self, 'blocking_tasks', 0)  # Flag to define precedence constraint behavior.
        self.all_stores_monitoring = get_param(self, 'all_stores_monitoring', 0)  # Flag to plot all the stores monitoring.
        self.print_quest_flag = get_param(self, 'print_quest_flag', 0)  # Flag to print the question to show specific solutions.
        self.buffers_content_graph_flag = get_param(self, 'buffers_content_graph_flag', 1)  # Flag to plot the buffers content graph (get_sys_graph).
        self.repeat_opt_Ts = get_param(self, 'repeat_opt_Ts', 0)  # Flag to repeat the optimization for a different Ts.
        self.repeat_opt_HIH = get_param(self, 'repeat_opt_HIH', 0)  # Flag to repeat the optimization by HIH.
        self.new_Ts = 0  # New Ts to repeat the optimization if 'repeat_opt_Ts' is True. [s]
        self.factory_data_Ts = 0  # Factory data Ts to reset if 'repeat_opt_Ts' is True. [s]
        self.x_increments = collections.defaultdict(list)
        self.informed_duration_flag = 0  # Flag to enable informed durations for the tasks.
        
        # GA related.
        self.ga_fixing_flag = 0  # Flag to enable GA fixing of the tasks (before automatic_mode).
        self.ga_generations = getattr(self, 'ga_generations', 100)
        self.initial_pop_path = os.path.join('Data', 'Outputs', 'ga_initial_pop.csv')  # GA population: written by Foundational runs with n_allowed_lines = 1, read by the GA. A .csv path is one shared file; any other path is a folder with one file per run (s<seed>.csv).
        self.ga_builtin = getattr(self, 'ga_builtin', False)  # Falg to enable "pure" PyGAD: built-in crossover and mutation.
        self.ga_ablation = getattr(self, 'ga_ablation', False)

        # Execution Settings
        self.final_print_flag = get_param(self, 'final_print_flag', 1)  # Flag to print the final results summary.
        self.show_sys_graph_flag = get_param(self, 'show_sys_graph_flag', 0)  # Flag to show the system graph plot.

        # Weights.
        self.weights = get_param(self, 'weights', {'time': 1,
                                                'cost': 0,
                                                'freshness': 0,
                                                'lines': 0,
                                                'starts': 1,
                                                'quantities': 1})

        # Internal settings.
        self.modelling_case = 1  # 0: JSSP+GA; 1: Full FJSSP-LCB; 2: Model conditionated by previous tasks; 3: Benchmark model.
        self.fix_schedule_quick_flag = 0 # Flag to enable quick method.
        self.update_Ts_flag = 0  # Flag to adjust the Ts before every optimization.
        self.combined_makespan_obj = 0  # Flag to enable both the current iteration makespan and the whole one.

        # Pre-Processing & Reduction settings.
        self.kbfba_flag = get_param(self, 'kbfba_flag', 0)  # Flag to enable final stores allocation (KBFBA).
        self.kbfba_w_B = get_param(self, 'kbfba_w_B', 1)  # KBFBA weight of the number of used final buffers.
        self.kbfba_w_W = get_param(self, 'kbfba_w_W', 1)  # KBFBA weight of the number of activated slots (thesis 'slot-focused': 10).
        self.kbfba_time_constraint_flag = 0  # Flag to enable time constraints in FJSSP from KBFBA. PENDING TO improve for better feasibility!
        self.time_in_buffer = 3600 # Estimed time [in seconds] that products stay in the final buffers.
        self.reduce_domains_flag = 0  # Flag to reduce variables' domains.
        self.hint_from_last_flag = 0  # Flag to hint tasks related variables.
        self.sort_orders = 0  # Flag to force the orders to be executed according the delivery dates.

        # Solver settings.
        self.debugging_flag = 0  # Flag to activate debugging bools and constraints.
        self.multiple_solutions = 0  # Flag for the solver to get not only the optimal solution but also some feasible ones.
        self.workers_num = os.cpu_count() - 4  # Parameter to modify the number of CPU cores demanded.
        self.solver_fb = False  # True if self.automatic_mode else True  # Flag to activate detailed logging of search progress (solver output feedback).
        self.first_sol_flag = False  # Flag for stopping the solver when a first feasible solution is found.
        
        # Time windows settings.
        self.solver_timeout_s = 7200  # Timeout for the solver [s] (260).
        self.hard_timespan = 24*3600
        self.solver_margin = 2*3600
        self.max_delivery = 0
        self.hard_timespan_flag = False  # Flag to enable all the orders to have the same delivery time.

        # Modeling options.
        self.model_with_product_alloc = 1  # Flag to activate product allocation related constraints.
        self.built_in_nov = 1  # Flag to use an ortools method for the lines and trucks no overlap constraints (mathematically otherwise).
        self.delivery_margin = 1  # Margin to join orders (must be > 0).
        self.large_limit = int(300) if self.modelling_case == 3 else int(999999)
        self.make_simulation = 1  # Flag to simulate buffers.
        self.max_orders_division = 3  # Maximum factor for the orders batching/division (must be > 0).
        self.parallel_Ts = 0  # Flag to implement separate Ts modelling for tasks and buffers.
        self.sorting_sets = [(['delivery', 'product', 'quantity'], [True, True, False]),
                             (['quantity', 'delivery', 'product'], [True, True, True])]
        self.target_store_level = 1  # Stores' level (position in thse graph from the formula) to reduce.
        self.reduced_domains = None  # Dict with the model variables indexes as keys containing their corresponding domains from the lasst optimization.
        
        # Plotting settings.
        self.markersize = 10  # Flag to add the tasks' processes by labels in the Gantt chart.
        self.plt_height = 7  # Figure height reference.
        self.plt_width = 7  # Figure width reference.
        self.show_hint_comparison = 0  # Flag to plot the comparison between the hint and the optimal solution.
        self.show_process = 1  # Flag to add the tasks' processes by labels in the Gantt chart.
        self.show_process_fontsize = 6  # Flag to add the tasks' processes by labels in the Gantt chart.
        self.show_sol_verbose = 0  # Verbose flag for a pretty solution printing from the 'show' method.
        self.show_speeds_n_processes = 0  # Flag to plot the lines' speeds and stores' capacities in the reduced system graph.
        self.show_tasks_ints = 1  # Flag to plot the stores' contributions and removals marks in the Gantt chart.
        
        # Constants & Misc settings.
        self.blankspaces = "          "  # Exact number of blankspaces to print in line with the custom timestamp.
        self.no_sol_str = 'NO SOL'  # Process name for the pick-ups.
        self.pick_up_process = 'DEL'  # Process name for the pick-ups.
        self.remove_process = 'REM'  # Process name for the pick-ups.
        self.separator = ';'  # Char to split the stores in the lines' pandas dataframe.
        self.shapes = ['o', 's', 'v']  # Shapes related to the nodes' roles, for graphs plotting.
        self.shapes = ['o', 's', 'v']  # Shapes related to the nodes' roles, for graphs plotting.
        
        # Colors.
        self.contribution_color = (0.2, 0.8, 0.2)
        self.gray = (0.8, 0.8, 0.8)
        self.infinite_color = (1, 0.33, 0)
        self.line_color = "#7171C6"
        self.null_color = (0.5, 0.5, 0.5)
        self.removal_color = (0.8, 0.2, 0.2)
        self.store_color = "#63B8FF"
        self.truck_color = "#8FBC8F"
        self.G_colors = [self.line_color, self.store_color, self.truck_color]
        
        # Initialization of main variables.
        self.nodes_use_cnt = None  # Dict with nodes as keys containing the sum of tasks they are involved in.
        self.groups_db = pd.DataFrame()  # Solutions info pandas dataframe.
        self.og_G = None  # Original indexes based graph.
        self.og_Gid = None  # Original ids based graph.
        self.og_lines = pd.DataFrame()  # Lines pandas dataframe.
        self.og_orders = pd.DataFrame()  # Orders pandas dataframe.
        self.factory_og_orders = None  # Immutable factory_data_Ts snapshot of og_orders. update_Ts always rescales from here so round-trips never accumulate floor/ceil rounding error.
        self.factory_og_lines  = None  # Immutable factory_data_Ts snapshot of og_lines, same purpose.
        self.raw_orders = pd.DataFrame()  # Orders pandas dataframe.
        self.og_stores = []  # List with all original stores details.
        self.O2color = {}  # Dict with the orders ids as keys containing their corresponding colors.
        self.P2color = {}  # Dict with the products as keys containing their corresponding colors.
        self.P2hatch = {}  # Dict with the products as keys containing their corresponding hatches.
        self.P2process2color = {}  # Dict with the products as keys containing a nested dict with the processes as keys containing their corresponding colors.
        self.process2color = {}  # Dict with the processes as keys containing their corresponding colors.
        self.problems = []  # List to save detected problems as strings.
        self.reversed_formulas = {}  # Dict with the products as keys containing their inverse production formulas.
        self.sols_db = pd.DataFrame()  # Solutions info pandas dataframe.
        self.timespan = 0
        self.absolute_start = -1
        self.Oids_groups = []  # List to manage the orders groups belonging to different timespans (NEW MAIN).
        self.Oids_groups_by_Q = []  # List to manage the orders groups to chain.
        self.Oids_per_Ts = []  # List to manage the orders groups separation according Ts.
        self.Tss_4_jobs = []  # List to manage the orders groups separation according Ts.
        self.GA_sols = []  # List to save the solutions obtained by the GA.
        
        # Population & Solutions Variables.
        self.get_sys_cnt = -1  # 'get_sys_graph' method executions counter.
        self.groups_times = []  # List to save the running time for each orders' group optimization.
        self.O2P_sol = None  # Dict with orders' ids as keys containing their available production paths' ids.
        self.pop = collections.defaultdict(list)  # Whole solutions dictionary.
        self.rescaled_tasks = None  # Holds rescaled tasks from update_Ts for the next iteration; keeps pop frozen.
        self.quick_indexes = set()  # List to save the indexes corresponding to quick schedules.
        self.optimal_reached = None  # Optimal solution reached feedback boolean.
        self.last_sols_num = None  # Last optimization's solutions number.
        self.hint_reached = None  # Hint reached feedback boolean.
        self.hint_optimal_reached = None  # Optimal hint reached feedback boolean.
        self.optimizations_cnt = -1
        self.trials_cnt = -1

    def initialize(self):
        ################################### READ-VALIDATE INPUT DATA ###############################
        # Check if input is file1 and file2, or if its [file1, file2].
        orders_data_0 = json.load(open('Data\\Orders\\' + self.order_name + '.json'))
        if type(orders_data_0) is list:
            factory_data = orders_data_0[0]['Planta']
            self.fac_name = ''
            orders_data = {}
            orders_data['orders'] = orders_data_0[0]['Orders']
            self.hard_timespan_flag = True
        else:
            factory_data = json.load(open('Data\\Factories\\' + self.fac_name + '.json'))
            orders_data = orders_data_0

        # Read and save factory data.
        self.formulas = factory_data['formulas']
        self.factory_data_Ts = self.Ts # factory_data['Ts']  # [s]

        # Check the products have a unique formula.
        unique_products = list(set(self.formulas.keys()))
        if not (len(list(self.formulas.keys())) == len(unique_products)):
            self.problem_found(f"There are products with more than one formula!")
            return
        for product in unique_products:
            formula = self.formulas[product]
            self.reversed_formulas[product] = nx.to_dict_of_dicts(nx.DiGraph.reverse(nx.DiGraph(formula)))
            if not (sorted(aux.remove_common(aux.get_parent_nodes(formula), list(formula.keys()))) == sorted(aux.get_x_dict_values(formula))):
                self.problem_found(f"Inconsistent formula for product {product}.")
                return

        aux.timed_print(f"Formulas checked.")

        self.session_name = f"{self.fac_name} - {self.order_name}"

        ################################### BUILD ORDERS DATAFRAMES ###############################
        # Generate orders/jobs dataframes.
        LProcess = []
        cProcess = 0
        for order_id, order in enumerate(orders_data['orders']):    
            # Save products as strings and check they have existent formula.
            product = str(order['product'])
            if product not in self.formulas.keys():
                self.warn(f"'init': product {product} has no formula.")
                continue

            # Parse the provided dates.
            try:
                req = aux.translate_date(order['request_date'] if 'request_date' in order.keys() else order['xFechaInicioLote'])
                dely = aux.translate_date(order['delivery_date'] if 'delivery_date' in order.keys() else order['xFechaFinLote'])
                q = int(order['quantity'])

                # Build orders' dataframe.
                if req < dely and self.min_q_allowed < q:
                    # Build the OG orders' dataframe.
                    df = pd.DataFrame({'product': product,
                                    'quantity': q,
                                    'request': req,
                                    'delivery': dely,
                                    'OGid': order['Id'] if 'Id' in order.keys() else (order['xPlanificacion_id'] if 'xPlanificacion_id' in order.keys() else None)}, index=[order_id])
                    self.og_orders = pd.concat([self.og_orders, df])
                else:
                    self.problem_found(f" 'init': the order {order['xPlanificacion_id'] if 'xPlanificacion_id' in order.keys() else None} for product {product} has invalid data (Dates: {req}-{dely}; Quantity: {q}).")
                    return
            except ValueError as ve:
                self.problem_found(
                    f" 'init': the date format for order {order_id} is not the expected one. [ValueError: {ve}]")

        aux.timed_print(f"{aux.highlight(self.og_orders.shape[0])} orders read.")
        self.raw_orders = copy.deepcopy(self.og_orders)
        self.warn("SAVING RAW ORDERS IN INITALIZE!")


        # Save the sum of all ordered quantities.
        self.total_q = int(math.ceil(sum(self.og_orders['quantity']))) if len(self.og_orders.index) else 0
        if self.total_q <= 0:
            self.problem_found(f"init: the orders are null.")
            return

        ################################### SET TIMESTART 0 ###############################
        # Declare a starting moment T0, and change dates to time_instants rel to the T0.
        # Apply timespan such that [max req. -> 0 , max del.].
        self.P2del2q = {}  # Dict with the products as keys containing a nested dict with the delivery dates as keys containing the total amount to produce.
        # self.request_0 = min(self.og_orders['request'] if len(self.og_orders.index) else [0])
        self.request_0 = int(datetime.datetime.fromtimestamp(min(self.og_orders['request']) if len(self.og_orders.index) else 0).replace(hour=0, minute=0, second=0).timestamp()) if self.hard_timespan_flag else min(self.og_orders['request']) if len(self.og_orders.index) else 0
        if self.hard_timespan_flag: self.warn(f"HARD timespan activated! All the orders will have the same delivery time: {aux.time_corrector(self.hard_timespan)} from {datetime.datetime.fromtimestamp(self.request_0).strftime('%Y-%m-%dT%H:%M:%S')}.")
        self.delivery_0 = max(self.og_orders['delivery'] if len(self.og_orders.index) else [0])
        for order_id, order in self.og_orders.iterrows():
            product = order['product']
            q = order['quantity']

            # Update the original orders dataframe and list with the corrected dates.
            corrected_req = math.ceil((order['request'] - self.request_0) / self.Ts)
            corrected_del = math.floor((order['delivery'] - self.request_0) / self.Ts)

            self.og_orders.at[order_id, 'request'] = 0 if self.hard_timespan_flag else corrected_req
            self.og_orders.at[order_id, 'delivery'] = self.hard_timespan/self.Ts if self.hard_timespan_flag else corrected_del

            if product in self.P2del2q.keys():
                if corrected_del in self.P2del2q[product].keys():
                    self.P2del2q[product][corrected_del] += q
                else:
                    self.P2del2q[product][corrected_del] = q
            else:
                self.P2del2q[product] = {}
                self.P2del2q[product][corrected_del] = q
        
        self.timespan = max(self.og_orders['delivery'] if len(self.og_orders.index) else [0]) - min(self.og_orders['request'] if len(self.og_orders.index) else [0])
        if self.timespan <= 0: self.problem_found(f"init: 0 timespan, inconsistent orders dates...")
        self.new_delivery = self.timespan  # Variable to interact with windowClass, to filter orders with the scrollBar.
        aux.timed_print(f"Orders corrected ({aux.highlight(f'Ts={aux.time_corrector(self.Ts)}')}; Timespan={aux.time_corrector(self.timespan)} from max dates).")

        ################################### BUILD LINES DATAFRAME ###############################
        # Check lines definition and define their related variables.
        cnt = -1  # Lines counter = index.
        for line_id, line in enumerate(factory_data['lines']):
            # Check for correct input and coherence data.
            if line_id == line['id']:
                if 0 < line['speed'] and 0 < line['cost']:
                    if len(line['in_stores']) and len(line['out_stores']) and max(line['in_stores']) < len(
                            factory_data['stores']) and max(line['out_stores']) < len(factory_data['stores']):
                        for process in line['processes']:
                            cnt += 1

                            speed = grid_speed(self, line['speed'], self.default_Ts, self.Ts)
                            if speed == 1:
                                self.warn(f"L{line_id} speed ({line['speed'] * self.Ts / self.default_Ts}) rounded to 1.")

                            # Build lines' dataframe.
                            df = pd.DataFrame({'id': line['id'],
                                               'name': line['name'].split('_')[0],
                                               'process': process,
                                               'speed': speed,
                                               'cost': int(math.ceil(line['cost'])),
                                               'in_stores': self.separator.join(
                                                   str(v) for v in line['in_stores']),
                                               'out_stores': self.separator.join(
                                                   str(v) for v in line['out_stores']),
                                               'product': "",
                                               'fix_cost': 0}, index=[cnt])
                            self.og_lines = pd.concat([self.og_lines, df])

                    else:
                        self.problem_found(
                            f" 'init': line {line_id} has not enough stores or includes an unidentified one.")
                else:
                    self.problem_found(f"init: line {line_id} has inconsistent data.")
            else:
                self.problem_found(
                    f" 'init': inconsistent line id ({line_id} =? {line['id']}), they must be correlated with the JSON list position.")
        self.max_og_line_id = max(self.og_lines['id'])+1


        # Add a unique fast final line.
        all_products = list(self.og_orders['product'].unique()) if len(self.og_orders.index) else []
        self.P2color = aux.get_colors_dict(all_products)
        cnt += 1
        df = pd.DataFrame({'id': max(self.og_lines['id'])+1,
                            'name': f"Fast Truck",
                            'process': self.pick_up_process,
                            'speed': self.large_limit,
                            'cost': 1,
                            'in_stores': '',
                            'out_stores': '',
                            'product': self.separator.join(all_products),
                            'fix_cost': 1}, index=[cnt])
        self.og_lines = pd.concat([self.og_lines, df])

        # Empty remaining stock in intermediate buffers.
        cnt += 1
        df = pd.DataFrame({'id': max(self.og_lines['id'])+1,
                            'name': f"Removing",
                            'process': self.remove_process,
                            'speed': self.large_limit,
                            'cost': 1,
                            'in_stores': '',
                            'out_stores': '',
                            'product': self.separator.join(all_products),
                            'fix_cost': 1}, index=[cnt])
        self.og_lines = pd.concat([self.og_lines, df])
        self.remove_node = f"L{df['id'].values[0]}"

        aux.timed_print(f"{aux.highlight(len(factory_data['lines']))} lines booked (single expedition line).")
            # f" booked.\n{self.blankspaces}Min speed: {Fore.LIGHTRED_EX}{min(list(self.og_lines['speed']))}"
            # f"{Style.RESET_ALL}\n{self.blankspaces}Min {aux.highlight(self.pick_up_process)} speed: {Fore.LIGHTRED_EX}{min(list(self.og_lines[self.og_lines['process'] == self.pick_up_process]['speed']))}{Style.RESET_ALL}")

        ################################### BUILD STORES LIST ###############################
        # Check stores definition and define their related variables.
        id2indx = collections.defaultdict(list)
        cnt = 0
        self.max_capacity = 0
        self.min_capacity = 999999999
        excluded_small_buffers = []  # Buffers below min_buff_q.
        for store_id, store in enumerate(factory_data['stores']):
            # Check for correct input.
            if store['id'] == store_id:
                if 'name' not in store:  # Define a default name.
                    store['name'] = f"S{store_indx}"

                if not len(store['products']):
                    self.problem_found(f" 'init': the store {store_id} has no products.")
                    continue
                    
                if not 0 < store['max_capacity'] and 0 <= store['curr_capacity'] <= store['max_capacity']:
                    self.problem_found(f" 'init': the store {store_id} has inconsistent capacity data.")
                    continue

                if not store['is_special'] and store['max_capacity'] < self.min_buff_q:  # Marginal bin: not part of the shop graph.
                    excluded_small_buffers.append(store_id)
                    continue

                if store['is_special']:  # Special means like an infinite store.
                    cnt += 1
                    # Define a large store for each associated product and for each direction (I/O, from the stores point of view).
                    for product in store['products']:
                        if product in all_products:
                            store_indx = len(self.og_stores)
                            id2indx[store_id].append(store_indx)  # Random original id between the options.
                            store['name'] = f"{store_id}_{product}_{store['name']}"
                            q = int(sum(self.og_orders[self.og_orders['product'] == product]['quantity']) if len(self.og_orders.index) else 0)
                            self.og_stores.append(StoreClass(store['id'],
                                                            store['name'],
                                                            [product],
                                                            product,
                                                            0,
                                                            int(max(store['max_capacity'], q*2)),
                                                            self.timespan))

                elif store['curr_product'] in all_products + ["-1"]:
                    store_indx = len(self.og_stores)
                    id2indx[store_id].append(store_indx)
                    self.og_stores.append(StoreClass(store['id'],
                                                    store['name'],
                                                    [p for p in store['products'] if p in all_products],
                                                    store['curr_product'],
                                                    int(math.floor(store['curr_capacity'])),
                                                    int(math.floor(store['max_capacity'])),
                                                    self.timespan))
                            
                    if self.max_capacity < int(math.floor(store['max_capacity'])):
                        self.max_capacity = int(math.floor(store['max_capacity']))
                    if int(math.floor(store['max_capacity'])) < self.min_capacity:
                        self.min_capacity = int(math.floor(store['max_capacity']))
            else:
                self.problem_found(f" 'init': wrong store id ({store_id} =? {store['id']}), they must be correlated with the JSON list position.")

        aux.timed_print(f"{aux.highlight(len(self.og_stores))} stores saved w/ capacities c [{self.min_capacity}, {self.max_capacity}].")
        if excluded_small_buffers:
            aux.timed_print(f"{len(excluded_small_buffers)} buffers below min_buff_q={self.min_buff_q} left out of the shop graph.")

        ################################### PRE-PROCESS STORES ROLES (1) ###############################
        # Separate storages in [initial, intermediate, final].
        # Identify the role of the stores and change the stores references from ids to indexes in the lines' dataframe.
        aux.timed_print(f"Proceeding{' to drop orders already fullfilled & ' if self.serve_stock_flag else ' '}to optimize missing initial stock...")
        self.og_P2initial_stores = collections.defaultdict(set)
        self.P2possible_initial_stores = collections.defaultdict(set)
        self.og_P2final_stores = collections.defaultdict(set)
        L2in = collections.defaultdict(set)  # Dict with the lines' indexes as keys containing their related input stores.
        L2out = collections.defaultdict(set)  # Dict with the lines' indexes as keys containing their related output stores.
        self.ready_O2S = collections.defaultdict(set)  # Dict with the orders' ids as keys containing the stores with enough quantity to already serve them.
        superfluous_stores = set()
        self.curr_orders = self.og_orders.copy()
        S2P_bools = collections.defaultdict(list)  # Dict with the stores' indexes as keys containing bool lists for each product.
        model = cp_model.CpModel()
        for product in all_products:
            formula = self.formulas[product]
            reversed_formula = self.reversed_formulas[product]  # Reverse formula is used to avoit falling on detect an initial stock missing, but later can the order be directly served, so no required intial stock needed eventually.
            phases = aux.get_phases(reversed_formula)
            for phase_indx, phase in enumerate(phases):
                for process_indx, process in enumerate(phase):
                    if process_indx:
                        self.problem_found(f"More than 1 process in a phase {len(phases)-phase_indx-1}: {phase}?")
                    total_q = sum(self.curr_orders[self.curr_orders['product'] == product]['quantity']) if len(self.curr_orders.index) else 0
                    curr_initial_stores = set()
                    possible_inital_indxs = set()
                    for line_indx, line in self.og_lines[self.og_lines['process'] == process].iterrows():
                        if process not in [self.pick_up_process, self.remove_process]:
                            for store_id_str in line['in_stores'].split(self.separator):
                                store_id = int(store_id_str)
                                store_indx_list = id2indx[store_id]

                                if len(store_indx_list) == 1:
                                    store_indx = store_indx_list[0]
                                    store = self.og_stores[store_indx]

                                    L2in[line_indx].add(store_indx)
                                    possible_inital_indxs.add(store_indx)
                                    if not len(self.reversed_formulas[product][process]) and store.initial_stock and store.initial_product == product:  # It is an initial process.
                                        self.og_P2initial_stores[product].add(store_indx)
                                        curr_initial_stores.add(store_indx)
                                else:  # Special store.
                                    for store_indx in store_indx_list:
                                        store = self.og_stores[store_indx]

                                        if product in store.products:
                                            possible_inital_indxs.add(store_indx)
                                            if len(self.reversed_formulas[product][process]):
                                                L2in[line_indx].add(store_indx)
                                            elif store.initial_product == product and store.initial_stock:  # It is an initial process.
                                                L2in[line_indx].add(store_indx)
                                                self.og_P2initial_stores[product].add(store_indx)
                                                curr_initial_stores.add(store_indx)

                            for store_id_str in line['out_stores'].split(self.separator):
                                store_id = int(store_id_str)
                                store_indx_list = id2indx[store_id]
                                
                                if len(store_indx_list) == 1:
                                    store_indx = store_indx_list[0]
                                    store = self.og_stores[store_indx]

                                    L2out[line_indx].add(store_indx)
                                    if formula[process] == [self.pick_up_process]:  # It is a final process.
                                        if self.serve_stock_flag and store.initial_stock and store.initial_product == product:
                                            # Normal orders.
                                            for order_id, order in self.curr_orders[self.curr_orders['product'] == product].iterrows():
                                                if order_id not in self.ready_O2S.keys() and order['quantity'] <= store.initial_stock:
                                                    self.ready_O2S[order_id].add(store_indx)
                                                    print(Fore.LIGHTGREEN_EX + f"O{order_id} ({order['OGid']}) served by S{store.id}/{store_indx}: {store.initial_stock}-{order['quantity']} ({store.initial_product}=?{order['product']})." + Style.RESET_ALL)
                                                    store.initial_stock -= order['quantity']
                                                    self.curr_orders = self.curr_orders.drop(order_id)
                                            
                                            # Second checking after the for loop.
                                            remaining_q = sum(self.curr_orders[self.curr_orders['product'] == product]['quantity']) if len(self.curr_orders.index) else 0
                                            if not remaining_q and store.initial_stock:
                                                superfluous_stores.add(store_indx)
                                                print(Fore.LIGHTRED_EX + f"Superfluous S{store.id}/{store_indx}: remaining {store.initial_stock} of {store.initial_product}, but no orders for it." + Style.RESET_ALL)
                                            elif store.initial_stock <= remaining_q:
                                                self.og_P2final_stores[product].add(store_indx)
                                        else:
                                            self.og_P2final_stores[product].add(store_indx)
                                else:
                                    for store_indx in store_indx_list:
                                        store = self.og_stores[store_indx]

                                        if product in store.products:
                                            L2out[line_indx].add(store_indx)
                                            if formula[process] == [self.pick_up_process]:  # It is a final process.
                                                self.og_P2final_stores[product].add(store_indx)

                    if phase_indx == len(phases)-1 and self.modelling_case != 3:  # Make initital stock checking.
                        total_q = sum(self.curr_orders[self.curr_orders['product'] == product]['quantity']) if len(self.curr_orders.index) else 0
                        if sum([self.og_stores[store_indx].initial_stock for store_indx in curr_initial_stores]) < total_q:
                            # self.warn(f"init: not enough initial stock for {product} in {process} ({total_q} <? {sum([self.og_stores[store_indx].initial_stock for store_indx in curr_initial_stores])}) --> indxs={curr_initial_stores} ; ids={[self.og_stores[store_indx].id for store_indx in curr_initial_stores]} ; possible ids:{possible_inital_indxs}")
                            self.P2possible_initial_stores[product] = set(possible_inital_indxs)
                            curr_bools = []
                            if len(list(self.og_P2initial_stores[product])):
                                for store_indx in self.og_P2initial_stores[product]:
                                    store = self.og_stores[store_indx]
                                    if store.initial_stock < total_q:
                                        q = int(total_q*1.5)
                                        store.max = max(store.max, q)
                                        store.initial_stock = q
                                        if store.initial_product != product:
                                            store.initial_product = product
                                        self.warn(f" 'init': w/ opt; S{store.id}/{store_indx} initial increased to {q} for {product}.")
                            else:
                                for si in possible_inital_indxs:
                                    si_P_bool = model.NewIntVar(0, 1, f"{si}_{product}")
                                    S2P_bools[si].append(si_P_bool)
                                    curr_bools.append(si_P_bool)
                                model.Add(sum(curr_bools) == 1)
                        else:
                            for store_indx in curr_initial_stores:
                                store = self.og_stores[store_indx]
                                if store.initial_stock < total_q:
                                    q = int(total_q*1.5)
                                    store.max = max(store.max, q)
                                    store.initial_stock = q
                                    if store.initial_product != product:
                                        store.initial_product = product
                                    self.warn(f" 'init': S{store.id}/{store_indx} initial increased to {q} for {product}.")

            # Save the corresponding input stores' indexes for the trucks (the only lines that have an associated product).
            for line_indx, truck in self.og_lines[self.og_lines['process'] == self.pick_up_process].iterrows():
                if product in truck['product'].split(self.separator):
                    L2in[line_indx] |= self.og_P2final_stores[product]
        
        ################################### CREATE INITIAL STORES CONTAINING NEEDED STOCKS ###############################
        # In case there's not enough Initial Stock, create missing Stock.
        # Solve a CP model to assign missing initial stocks.
        for si in S2P_bools.keys():
            model.Add(sum(S2P_bools[si]) <= 1)
        model.Maximize(sum(aux.get_x_dict_values(S2P_bools)))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 60
        fb = solver.Solve(model)
        do_feedback(self, fb)
        # Get feedback about the model.
        validation = model.Validate()
        if validation:
            aux.timed_print(Fore.LIGHTYELLOW_EX + 'VALIDATION:\n' + validation + Style.RESET_ALL)

        if fb == cp_model.FEASIBLE or fb == cp_model.OPTIMAL:
            print()
            already_used_tuples = []
            cnt = 0
            for si in S2P_bools.keys():
                for b in S2P_bools[si]:
                    product = b.Name().split('_')[1]
                    tupla = (si, product)
                    if tupla not in already_used_tuples:
                        already_used_tuples.append(tupla)
                        if solver.Value(b):
                            cnt += 1
                            store = self.og_stores[si]
                            q = sum(self.curr_orders[self.curr_orders['product'] == product]['quantity']) if len(self.curr_orders.index) else 0
                            q = int(q*1.5)
                            if store.max < q:
                                store.max = q
                                self.warn(f" 'init': min capacity of S{store.id}/{si} increased to {q} for product {product}.")
                            store.initial_product = product
                            store.initial_stock = q
                            store.buff_sequence = [q]
                            store.P_sequence = [[product]]
                            self.og_P2initial_stores[product].add(si)
                            superfluous_stores.discard(si)
                            formula = self.formulas[product]
                            phases = aux.get_phases(formula)
                            first_process = list(phases[0])[0]
                            for line_indx, line in self.og_lines[self.og_lines['process'] == first_process].iterrows():
                                L2in[line_indx].add(si)
                            print(Fore.LIGHTBLUE_EX + f"Initial stock assigned to S{store.id}/{si}: {store.initial_stock}=?{q} of {store.initial_product}." + Style.RESET_ALL)

        if cnt: print(Back.CYAN + Fore.BLACK + f"Created fake stock for {cnt}/{len(all_products)} ({round(100 *cnt/len(all_products), 2)} %)" + Style.RESET_ALL)

        # Do feedback about reductions and modifications.
        if len(self.curr_orders.index) != len(self.og_orders.index):
            aux.timed_print(f"{len(self.og_orders.index)}->{aux.highlight(len(self.curr_orders.index))} reduced orders.")
        
        # Save remaining original orders and associate colors.
        self.og_orders = self.curr_orders.copy()
        self.O2color = aux.get_colors_dict(list(self.og_orders.index)) if not len(self.raw_orders.index) else aux.get_colors_dict(list(self.raw_orders.index))
        all_products = list(self.og_orders['product'].unique()) if len(self.og_orders.index) else []
        self.P2color = aux.get_colors_dict(all_products)
        
        ################################### PRE-PROCESS STORES ROLES (2) ###############################
        # Save the corresponding stores' indexes for the rest of the lines.
        for line_indx, line in self.og_lines.iterrows():
            self.og_lines.at[line_indx, 'in_stores'] = self.separator.join(str(v) for v in list(L2in[line_indx]))
            self.og_lines.at[line_indx, 'out_stores'] = self.separator.join(str(v) for v in list(L2out[line_indx]))

        # Check superfluous stores.
        sett0 = set([int(s) for sstr in self.og_lines['in_stores'] for s in sstr.split(self.separator)  if s != '']).symmetric_difference(set([int(s) for sstr in self.og_lines['out_stores'] for s in sstr.split(self.separator) if s != '']))
        for sett in self.og_P2initial_stores.values():
            sett0 -= sett
        for sett in self.og_P2final_stores.values():
            sett0 -= sett
        superfluous_stores |= sett0

        # Update stores references.
        new_stores = []
        og2new = {}
        self.Sid2indx = {}
        for store_indx, store in enumerate(self.og_stores):
            if store_indx not in superfluous_stores:
                og2new[store_indx] = len(new_stores)
                self.Sid2indx[store.id] = len(new_stores)
                new_stores.append(store)
        
        aux.timed_print(f"{len(factory_data['stores'])}->{len(self.og_stores)}->{aux.highlight(len(new_stores))} stores saved ({Fore.LIGHTRED_EX}{len(superfluous_stores)}{Style.RESET_ALL}=?{len(self.og_stores)-len(new_stores)} superfluous)" + f" and emptied!" if self.empty_buffers_flag else ".")
        
        new_P2initial_stores = {}
        new_P2final_stores = {}
        # for product in self.og_P2initial_stores.keys():
        for product in all_products:
            if not len(self.og_P2initial_stores[product]):
                self.problem_found(f"'init': no initial buffers for {product} !")
            elif 1 < len(self.og_P2initial_stores[product]):
                indexes = []
                caps = []
                for si in self.og_P2initial_stores[product]:
                    indexes.append(si)
                    caps.append(self.og_stores[si].max)
                if max(caps) < total_q*1.5:
                    self.warn(f"'init': not enough UNIQUE initial buffer capacity for {product} ({max(caps)} <? {total_q*1.5})!")
                else:
                    index = max(zip(indexes, caps), key=lambda x: x[1])[0]
                    self.og_stores[index].initial_stock = total_q*1.5
                    self.warn(f"INITAL STORES REDUCED from {self.og_P2initial_stores[product]} TO 1 !!!!!!!!!!!!")
                    
                    self.og_P2initial_stores[product] = {index}

            in_stores = self.og_P2initial_stores[product]
            out_stores = self.og_P2final_stores[product]
            new_P2initial_stores[product] = [og2new[store_idx] for store_idx in in_stores if store_idx not in superfluous_stores]
            new_P2final_stores[product] = [og2new[store_idx] for store_idx in out_stores if store_idx not in superfluous_stores]

        # Update old dictionaries.
        self.og_P2initial_stores = new_P2initial_stores
        self.og_P2final_stores = new_P2final_stores
        self.og_stores = new_stores
        for line_indx, line in self.og_lines.iterrows():
            new_in_stores = self.separator.join([str(og2new[int(i)])
                                                          for i in line['in_stores'].split(self.separator)
                                                          if i != '' and int(i) not in superfluous_stores])
            new_out_stores = self.separator.join([str(og2new[int(i)])
                                                          for i in line['out_stores'].split(self.separator) 
                                                          if i != '' and int(i) not in superfluous_stores])
            self.og_lines.at[line_indx, 'in_stores'] = new_in_stores
            self.og_lines.at[line_indx, 'out_stores'] = new_out_stores
        
        # Empty buffers if required.
        if self.empty_buffers_flag:
            initial_stores = aux.get_x_dict_values(self.og_P2initial_stores)
            for store_indx, store in enumerate(self.og_stores):
                if store_indx not in initial_stores:
                    store.initial_stock = 0
                    store.initial_product = -1
        
        # Freeze the factory_data_Ts state. update_Ts rescales from these snapshots, never from current (already-scaled) og_*.
        self.factory_og_orders = self.og_orders.copy()
        self.factory_og_lines  = self.og_lines.copy()
        ##################################### END INITIALIZE ###############################
    
    def reset(self):
        self.curr_orders            = self.og_orders.copy()                             # Current orders to be processed.
        self.lines                  = self.og_lines.copy()                              # Current lines to be used.
        self.stores                 = copy.deepcopy(self.og_stores)                     # Current stores to be used.
        self.P2initial_stores       = copy.deepcopy(self.og_P2initial_stores)           # Current initial stores per product.
        self.P2final_stores         = copy.deepcopy(self.og_P2final_stores)             # Current final stores per product.
        aux.timed_print(f"{Fore.LIGHTRED_EX}Reset.{Style.RESET_ALL}")
        if not len(self.problems): get_sys_graph(self)

        # Initialize available production paths.
        self.paths['using_bool']    = 0                                                 # Indicator to know if paths are being used.
        self.nodes_use_cnt          = {node: 0 for node in list(self.G.graph.nodes)}    # Counter of the times each node is used in the paths.
        self.O2P_sol                = collections.defaultdict(list)                     # Dict with the orders' ids as keys containing the paths assigned in the solution.
        save_all_paths(self)                                                            # Save all the possible paths in the factory according to the current lines and stores.

    ## MÈTODES PER A L'OPTIMIZE
    def reset_tasks(self):  # (re)Initialize the variables involved in the model.
        print(aux.highlight(f"{self.blankspaces} -> Memory usage: {psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2:.2f} MB"))
        self.quick_time = -1
        self.model = cp_model.CpModel()
        self.tasks = pd.DataFrame()
        self.terms = [0] * 6  # makespan, cost, freshness, lines, starts, quantity (bound to weights by name)
        self.full_objective = 0
        self.pending_pop = []
        self.nov = collections.defaultdict(list) if self.built_in_nov else {}
        self.makespan = 0
        self.makespan_norm = 1
        self.total_cost = 0
        self.lines_diffs = 0
        self.start_del_diffs = 0
        self.starts_sum = 0
        self.active_tasks_sum = 0
        self.active_starts_sum = 0
        self.speeds_sum = 0
        self.quantity_sum = 0
        self.max_starts_sum = 0
        self.max_speeds_sum = 0
        self.max_total_cost = 0
        self.max_q_sum_obj = 0
        self.max_freshness_sum = 0
        self.max_quantity_sum = 0
        self.norm_factor = 1
        self.boolean_cnt = 0
        self.continuous_cnt = 0
        self.constr_cnt = 0
        self.debug_bools = []
        self.debug_vars = []
        self.times2sort = collections.defaultdict(list)
        self.L2times = collections.defaultdict(list)
        self.L2intervals = collections.defaultdict(list)
        self.S2intervals = collections.defaultdict(list)
        self.task2path_bools = collections.defaultdict(list)
        self.init_task2path_bools = collections.defaultdict(list)
        self.already_added_stores = []
        self.already_added_steps = []
        self.active_path_bools = []
        self.tasks_edges = collections.defaultdict(list)
        self.tasks_reversed_edges = collections.defaultdict(list)
        self.updated_tasks = []  # List for avoid multiple updating of the same tasks.
        self.t2bools = collections.defaultdict(list)
        self.S2changes = collections.defaultdict(list)
        self.S2products = collections.defaultdict(list)
        self.S2drains = collections.defaultdict(list)  # mode 9: store -> [(k, r_bk, rho_bk)] residue drains
        self.S2drain_cap = {}  # store -> R_b (0: no drains)
        self.L2bools = collections.defaultdict(int)
        self.target_stores = []
        # (Re)-Initialize stores sequences.
        buffers_with_stock = []
        for store_indx, store in enumerate(self.stores):
            store.in_tasks = []
            store.out_tasks = []
            store.buff_sequence = [store.initial_stock for k in range(self.timespan + 1)]
            store.P_sequence = [([store.initial_product] if store.initial_stock else [-1]) for k in range(self.timespan + 1)]
            if store.initial_stock: buffers_with_stock.append(store_indx)
        print(Fore.MAGENTA + self.blankspaces + f"Buffers with initial stock: {sorted(buffers_with_stock)}" + Style.RESET_ALL)
        self.report = collections.defaultdict(set)
        self.activity = collections.defaultdict(set)
        
    def loop_prev(self):  # Initialization of the optimization iteration according to the user settings.
        # Reset so a stale rescaled version from a previous iteration is never reused —
        # but keep it across a same-group retry (HIH/Ts), where it is still valid and
        # must not silently fall back to pop[-1], which may sit at a different Ts.
        if not (self.repeat_opt_HIH or self.repeat_opt_Ts):
            self.rescaled_tasks = None
        self.curr_orders = self.og_orders.copy()
        
        match self.automatic_mode:
            case 0:  # No loop.
                pass
            case 1:  # Automatic loop.
                pass
            case 2:  # Ts
                update_Ts(self, self.Tss[0])
                self.Tss = self.Tss[1:]
            case 3:  # Conflicts fixing.
                if self.optimizations_cnt == 1:
                    self.modelling_case = 2
                    self.warn('Go buffers from tasks!')
                else:
                    self.modelling_case = 0
            case 4:  # Orders iteraton.
                self.curr_orders = self.og_orders.loc[[i for i in range(self.optimizations_cnt + 1) if i in self.og_orders.index]]
            case 5:  # Orders chaining.
                self.modelling_case = 2 if self.optimizations_cnt else 1

                # Decide the target Ts for this iteration:
                #   - repeat_opt_Ts: previous attempt failed, retry at self.new_Ts AND rewrite pop[-1] (the failed entry).
                #   - otherwise:     revert to factory_data_Ts for the next group; pop[-1] stays as the solved record.
                if self.repeat_opt_Ts:
                    target_Ts = self.new_Ts
                    self.repeat_opt_Ts = False
                    replace_pop = True
                else:
                    target_Ts = self.factory_data_Ts
                    replace_pop = False

                if self.Ts != target_Ts:
                    # Skip rescaling when pop[-1] came from QUICK — quick solutions aren't a trustworthy warm-start base.
                    if len(self.pop['tasks']) and self.optimizations_cnt and (len(self.pop['tasks']) - 1) not in self.quick_indexes:
                        # update_Ts always sets self.Ts/self.timespan to the new scale; the returned df is the
                        # rescaled warm-start. A .copy() guards pop[-1] from in-place mutation inside update_Ts.
                        rescaled, applied = change_Ts_holding(self, target_Ts, self.pop['tasks'][-1])
                        if not applied:
                            # The committed schedule cannot be held on target_Ts: stay at the current Ts.
                            # For an ASTR retry this means the HIH fallback at the current Ts instead.
                            self.rescaled_tasks = None
                            if replace_pop:
                                self.repeat_opt_HIH = True
                        else:
                            self.rescaled_tasks = rescaled
                            if replace_pop:
                                # Failed entry: overwrite the pop snapshot AT THE NEW SCALE. Use a copy so future
                                # mutations on rescaled_tasks (e.g. by add_conditionated_*) don't leak into pop[-1].
                                self.pop['tasks'][-1] = self.rescaled_tasks.copy()
                                self.pop['Ts'][-1] = self.Ts
                                self.pop['timespan'][-1] = self.timespan
                    else:
                        update_Ts(self, target_Ts)

                self.curr_orders = self.curr_orders.loc[self.Oids_groups_by_Q[self.optimizations_cnt]]
            case 6:  # Organize orders per Ts.
                self.modelling_case = 2 if self.optimizations_cnt else 1
                if self.Ts != self.Tss_4_jobs[self.optimizations_cnt]:
                    # Skip rescaling when pop[-1] came from QUICK — quick solutions aren't a trustworthy warm-start base.
                    if len(self.pop['tasks']) and self.optimizations_cnt and (len(self.pop['tasks']) - 1) not in self.quick_indexes:
                        rescaled, applied = change_Ts_holding(self, self.Tss_4_jobs[self.optimizations_cnt], self.pop['tasks'][-1])
                        self.rescaled_tasks = rescaled  # None if the group must stay at the current Ts
                    else:
                        update_Ts(self, self.Tss_4_jobs[self.optimizations_cnt])
                self.curr_orders = self.curr_orders.loc[self.Oids_per_Ts[self.optimizations_cnt]]
            case 7:  # Informed optimization.
                self.modelling_case = 1 if self.optimizations_cnt else 0
            case 8:  # Hinted optimization: case 0 → case 1 with warm-start hints.
                self.modelling_case = 1 if self.optimizations_cnt else 0
                self.hint_from_last_flag = bool(self.optimizations_cnt)
                if not self.optimizations_cnt and getattr(self, 'hint_timeout_s', 0):
                    self.solver_timeout_s = self.hint_timeout_s  # Set specific timeout for the hint.
                elif self.optimizations_cnt and getattr(self, 'full_timeout_s', 0):
                    self.solver_timeout_s = self.full_timeout_s
            case 9:  # HIH-hinted optimization: the QUICK ALL schedule (run in optimize) hints one case-1 solve.
                self.modelling_case = 1
                self.hint_from_last_flag = True
            case _:
                self.problem_found(
                    f" 'init': there is no automatic mode for {self.automatic_mode}.")

    def optimize(self):  # Perform the modelling and solving (loop).
        print(Fore.LIGHTMAGENTA_EX + '\n · Original orders group ·')
        og_orders_display = self.og_orders.copy()
        og_orders_display['formula'] = og_orders_display['product'].map(self.formulas)
        display(og_orders_display)
        self.relative_start = time.time()

        # Ensure one color per order.
        self.O2color = aux.get_colors_dict(list(self.og_orders.index))
        
        # Filtrem paths per deixar menys magatzems finals i menys paths.
        # Volem deixar un model més petit per optimitzar més ràpidament.
        if not len(self.problems):
            if self.kbfba_flag:
                aux.timed_print(Fore.GREEN + '·FINAL STORES ALLOCATION·' + Style.RESET_ALL)
                ## Tenim aquesta funció per filtrar menys magatzems finals, en cas que el sistema sigui molt gran.
                ## Fa un Max-Contribution per un Min-Paths.
                kbfba(self)
                aux.timed_print(Fore.RED + '·FINAL STORES ALLOCATION·' + Style.RESET_ALL)
            else:
                # Path pruning by heuristics or optimizing.
                aux.timed_print(Fore.GREEN + '·PATH PRUNING·' + Style.RESET_ALL)
                path_pruning(self)
                # for k, v in self.O2P_sol.items():
                #     print(aux.highlight(f"{k}: {[self.paths.loc[i]['path'] for i in v]}"))
                    # for i in v:
                    #     path_row = self.paths.loc[i]
                    #     for node in path_row['path'].split(self.separator):
                    #         if 'L' in node:
                    #             line_indx = int(node.split('L')[1])
                    #             line = self.og_lines.loc[line_indx]
                    #             print(f"{line['speed']}-{line['process']},", end='')
                    #         elif 'S' in node:
                    #             store_indx = int(node.split('S')[1])
                    #             store = self.og_stores[store_indx]
                    #             print(f"{store.id}:{store.max} {store.initial_product} {store.initial_stock},", end='')
                    # print()
                aux.timed_print(Fore.RED + '·PATH PRUNING·' + Style.RESET_ALL)

        # FJSSP-LCB CP Optimmization.
        aux.timed_print(Fore.CYAN + '·FJSSP-LCB·' + Style.RESET_ALL)
        
        match self.automatic_mode:  # Decide iterations for the main while-loop.
            case 0: self.max_sim_num = 1
            case 2: self.max_sim_num = len(self.Tss)
            case 3: self.max_sim_num = 2
            case 4: self.max_sim_num = len(self.og_orders)
            case 5: self.max_sim_num = math.ceil(len(self.og_orders)/self.n_orders_chained)
            case 6: self.max_sim_num = len(self.Tss_4_jobs)
            case 7: self.max_sim_num = 2
            case 8: self.max_sim_num = 2
            case 9: self.max_sim_num = 1
            case _: self.max_sim_num = 100

        # Apply quick for the whole production.
        # Mode 9 always runs it: its schedule is the warm start of the single CP solve.
        if not len(self.problems) and (self.quick_schedule_flag or self.automatic_mode == 9) and len(self.og_orders.index):
            aux.timed_print(Fore.GREEN + '·QUICK ALL·' + Style.RESET_ALL)
            self.curr_orders = self.og_orders.copy()
            # Mode 9: the model drains residues itself (buffer_dynamics, residue drains), so the hint keeps
            # HIH's inline REM tasks; they hint the drain variables. (Before 2026-11-16 the hint was built
            # without removal and residues could block a buffer for the whole day: E26 day-M.)
            quick_schedule(self)
            if self.hard_timespan_flag: save_output(self)
            aux.timed_print(Fore.RED + '·QUICK ALL·' + Style.RESET_ALL)
        quick_end = time.time()

        if self.ga_fixing_flag: fix_schedule_ga(self)
        model_filename = f"{self.session_name}_{str(self.Ts)}_{self.modelling_case}_{self.weights.values()}.txt"

        while self.optimizations_cnt < self.max_sim_num-1:
            self.optimizations_cnt += 1
            # Choose current orders and update Ts if required.
            self.loop_prev()
            
            if len(self.curr_orders.index) and self.repeat_opt_HIH:
                aux.timed_print(Fore.GREEN + '·FORCED HIH·' + Style.RESET_ALL)
                # Check conflicts.
                prev_report = self.pop['report'][-1].copy() if len(self.pop['report']) else []
                conflictive_tasks = []
                if len(prev_report):
                    conflictive_tasks = prev_report['conflicts']
                
                # Get previous tasks to chain (prefer rescaled warm-start over frozen pop entry).
                _base = self.rescaled_tasks if self.rescaled_tasks is not None else (self.pop['tasks'][-1].copy() if len(self.pop['tasks']) and (len(self.pop['tasks'])-1 not in self.quick_indexes) and self.optimizations_cnt else None)
                prev_tasks = _base.copy() if _base is not None else pd.DataFrame()
                prev_tasks = prev_tasks[0 < prev_tasks['quantity']].copy() if len(prev_tasks) else pd.DataFrame()

                if not len(self.problems): add_conditionated_quick(self, prev_tasks, conflictive_tasks)
                aux.timed_print(Fore.RED + '·FORCED HIH·' + Style.RESET_ALL)
            elif len(self.curr_orders.index):
                s = f"SOL {self.optimizations_cnt+1}/{self.max_sim_num}"
                if self.automatic_mode: aux.timed_print(f"{Fore.BLACK + Back.YELLOW}{Fore.BLUE}{s}{Style.RESET_ALL}")
                display(self.curr_orders)

                # # Apply quick to current orders.
                # if not len(self.problems) and self.quick_schedule_flag and self.automatic_mode:
                #     aux.timed_print(Fore.GREEN + '·QUICK·' + Style.RESET_ALL)
                #     quick_schedule(self)
                #     aux.timed_print(Fore.RED + '·QUICK·' + Style.RESET_ALL)

                # Modeling.
                self.relative_start = time.time()
                if not len(self.problems):
                    aux.timed_print(Fore.GREEN + '·MODELLING·' + Style.RESET_ALL + Fore.LIGHTBLUE_EX + f" ({self.modelling_case}" + (f", Ts={aux.time_corrector(self.Ts)}, {aux.time_corrector(self.timespan*self.Ts)})" if self.automatic_mode else ")") + Style.RESET_ALL)
                    loaded_model = os.path.exists(f"Data\\Models\\{model_filename}")
                    if loaded_model:
                        # self.reset_tasks()
                        text_format.Parse(Path(f"Data\\Models\\{model_filename}").read_text(), self.model.Proto())
                        aux.timed_print(f"{Fore.CYAN}LOAD model: {model_filename}{Style.RESET_ALL}")
                        if self.reduce_domains_flag and self.reduced_domains is not None: reduce_domains(self)
                    else:
                        match self.modelling_case:
                            case 0: # FJJSP
                                add_tasks_constraints(self)
                            case 1: # FJSSP-LCB
                                add_tasks_constraints(self)
                                add_buffers_constraints(self)
                            case 2: # FJSSP-LCB over fixed tasks.
                                # Check conflicts.
                                prev_report = self.pop['report'][-1].copy() if len(self.pop['report']) else []
                                conflictive_tasks = []
                                if len(prev_report):
                                    conflictive_tasks = prev_report['conflicts']
                                
                                # Get previous tasks to chain (prefer rescaled warm-start over frozen pop entry).
                                _base = self.rescaled_tasks if self.rescaled_tasks is not None else (self.pop['tasks'][-1].copy() if len(self.pop['tasks']) and (len(self.pop['tasks'])-1 not in self.quick_indexes) and self.optimizations_cnt else None)
                                prev_tasks = _base.copy() if _base is not None else pd.DataFrame()
                                prev_tasks = prev_tasks[0 < prev_tasks['quantity']].copy() if len(prev_tasks.index) else pd.DataFrame()

                                if not len(self.problems): add_conditionated_constraints(self, prev_tasks, conflictive_tasks)
                            case 3: # Benchmark.
                                add_BM_tasks_constraints(self)
                            case _:
                                self.problem_found(f"there is no modelling case {self.modelling_case}.")
                
                        # Define the objective terms.
                        if not len(self.problems):
                            define_objective(self) 
                            # Save the model for future executions, avoiding re-building it.
                            # Path(f"Data\\Models\\{model_filename}").write_text(text_format.MessageToString(self.model.Proto()))
                            # aux.timed_print(f"{Fore.LIGHTMAGENTA_EX}SAVED model: {model_filename}{Style.RESET_ALL}")
                            aux.timed_print(Fore.RED + '·MODELLING·' + Style.RESET_ALL)
                model_end = time.time()
                
                # Perform a hinting from the last optimization. 
                # Warm Start, comencem amb unes variables properes al valor òptim (segons la anterior optimització).
                # if not len(self.problems) and self.hint_from_last_flag and len(self.pop['with_buffers']):
                if not len(self.problems) and self.hint_from_last_flag and len(self.pop['tasks']):
                        if loaded_model: parse_variables(self)
                        hint_from_last(self)
                hint_end = time.time()
                
                # Solve the model.
                self.last_sols_num = 0
                if not len(self.problems):
                    aux.timed_print(Fore.GREEN + '·SOLVER·' + Style.RESET_ALL, '')
                    if self.reduce_domains_flag and self.reduced_domains is not None: reduce_domains(self)
                    solve(self, hint_end-quick_end)
                    
                    # After solving, we can save the redeuced search space from the variables domains tightening.
                    solving_runtime = time.time() - model_end
                    self.groups_times.append(solving_runtime)
                    if self.last_sols_num:
                        if not self.hint_from_last_flag and loaded_model and self.reduce_domains_flag: 
                            parse_variables_n_save_domains(self) # Save variables from the imported model to manage them later.
                        elif self.reduce_domains_flag:
                            save_domains(self)
                        aux.timed_print(Fore.LIGHTGREEN_EX + "     / )\n" + self.blankspaces + "    / /\n" + self.blankspaces + "__:' (____\n" + self.blankspaces + "    __((__)\n" + self.blankspaces + "   ___((___)\n" + self.blankspaces + "    __((__)\n" + self.blankspaces + "--.__((_)" + Style.RESET_ALL)
                    else:
                        if self.solver_timeout_s and self.solver_timeout_s < solving_runtime:
                            aux.timed_print(Fore.LIGHTYELLOW_EX + f"Not enough time for the solver could be the reason...\n" + self.blankspaces + "      _\n" + self.blankspaces + "    ,/_\\,\n" + self.blankspaces + "  ,/_/ \\_\\,\n" + self.blankspaces + " /_/ _o_ \\_\\ \n" + self.blankspaces + "/_/ (<@.) \\_\\ \n" + self.blankspaces + "  |  ,-,  |\n" + self.blankspaces + "  | / ._\\ |\n" + self.blankspaces + "  | \\ | / |\n" + self.blankspaces + "  |  '-'  |\n" + self.blankspaces + "  '--,o,--'\n" + self.blankspaces + "     | |\n" + self.blankspaces + "     | |\n" + self.blankspaces + "     | |\n" + self.blankspaces + "     J |\n" + self.blankspaces + "       |\n" + self.blankspaces + "       P\n" + Style.RESET_ALL)
                        else:
                            aux.timed_print(Fore.LIGHTRED_EX + "   ______\n" + self.blankspaces + "--'  _((_)\n" + self.blankspaces + "    __((__)\n" + self.blankspaces + "   ___((___)\n" + self.blankspaces + "__  __((__)\n" + self.blankspaces + "  \\ \\ \n" + self.blankspaces + "   \\ )" + Style.RESET_ALL)

                        # In case of not enough time, retry optimization with different Ts or with HIH, if not already done.
                        if not self.repeat_opt_HIH and self.automatic_mode in [5, 6]:
                            if not self.repeat_opt_Ts and self.automatic_mode == 5:
                                for i, Oids_group in enumerate(self.Oids_groups_by_Q):
                                    if Oids_group == list(self.curr_orders.index):
                                        self.new_Ts = self.Tss_4_jobs[i]
                                        if self.Ts != self.new_Ts:
                                            aux.timed_print(Fore.LIGHTYELLOW_EX + f"Trying best Ts={self.new_Ts} for the same jobs..." + Style.RESET_ALL)
                                            self.repeat_opt_Ts = True
                                            self.optimizations_cnt -= 1
                                            break
                            
                            # If previous checking is not satisfied, HIH is forced.
                            if not self.repeat_opt_Ts:
                                aux.timed_print(Fore.LIGHTYELLOW_EX + f"Trying HIH..." + Style.RESET_ALL)
                                self.repeat_opt_HIH = True
                                self.optimizations_cnt -= 1

                    aux.timed_print(Fore.RED + '·SOLVER·' + Style.RESET_ALL)

                    # Ask to plot the current solving.
                    if self.print_quest_flag: print_quest(self)
            else:
                self.warn(f"No current orders to optimize in iteration {self.optimizations_cnt}.")

        aux.timed_print(Fore.BLUE + '·FJSSP-LCB·' + Style.RESET_ALL)

    def increase_pop(self, solver, debug_strs, feedback=None, modelling_time=-1, solving_time=-1):  # Save a concrete solution to the whole population.
        index = len(self.pop['tasks'])
        if isinstance(solver, str):
            match solver:
                case "QUICK": self.quick_indexes.add(index)
                case "HIH": pass
                case "Fix": pass
                case "GA": pass
                case _: pass
            time_str = aux.time_corrector(solving_time)
            solver_str = solver
        else:
            time_str = f"{aux.time_corrector(modelling_time)}+{aux.time_corrector(solving_time)}/{aux.time_corrector(self.solver_timeout_s)}"
            solver_str = f"ortools-{self.modelling_case}"
        
        if feedback != self.no_sol_str:
            solved_tasks = self.tasks.copy() if isinstance(solver, str) else solve_tasks(self, self.tasks.copy(), solver)
            # Mode 9: residues were drained inside the model; its drains become the REM tasks and the
            # simulator does not derive its own.
            model_rems = not isinstance(solver, str) and any(self.S2drains.values())
            if model_rems: solved_tasks = drains_to_rem_tasks(self, solved_tasks, solver)
            solved_tasks = simulate_solution(self, solved_tasks, True if self.modelling_case and not isinstance(solver, str) else False,
                                             derive_removals=not model_rems)

            # Hard overlap check on the complete final solution (prev_tasks + new tasks).
            _final_nov = collections.defaultdict(list)
            for _, _t in solved_tasks[0 < solved_tasks['quantity']].iterrows():
                _final_nov[_t['node']].append((int(_t['start']), int(_t['end'])))
            _final_overlaps = check_overlapping(_final_nov)
            if _final_overlaps:
                self.problem_found(f"OVERLAP IN FINAL SOLUTION: {_final_overlaps}")

            # Task refinement (incremental method): compact the committed schedule before it is
            # propagated to the next sub-model. Its time is part of this iteration's runtime.
            if (self.live_fix_flag and not isinstance(solver, str) and not _final_overlaps
                    and self.modelling_case in (1, 2) and self.automatic_mode in (5, 6)):
                solved_tasks = refine_schedule(self, solved_tasks)
                self.live_fix_log.append(dict(self.live_fix_stats, iteration=self.optimizations_cnt))

            if self.n_allowed_lines == 1:
                genome = []
                for order_id in self.curr_orders.sort_values(by=['quantity'], ascending=[self.ascending_q_bool]).index:
                    genome.append(str(order_id))
                    flag = True
                    for task_id, task in solved_tasks[(0 < solved_tasks['quantity']) & (solved_tasks['order_id'] == order_id) & (solved_tasks['process'] != self.remove_process)].sort_values(by=['phase_indx'], ascending=[True]).iterrows():
                        if flag:  # Only for 1st iteration.
                            genome.append(str(task['path_id']))
                            flag = not flag
                        genome.append(str(task['start']))
                        genome.append(str(task['duration']))
                        genome.append(str(task['speed']))
                if self.initial_pop_path.endswith('.csv'):  # single shared file (append)
                    os.makedirs(os.path.dirname(self.initial_pop_path), exist_ok=True)
                    open(self.initial_pop_path, 'a').write(','.join(genome) + '\n')
                else:  # folder: one file per run, named by seed and overwritten (parallel-safe, no duplicates on rerun)
                    os.makedirs(self.initial_pop_path, exist_ok=True)
                    with open(os.path.join(self.initial_pop_path, f"s{int(getattr(self, 'random_seed', 0)):03d}.csv"), 'w') as f:
                        f.write(','.join(genome) + '\n')
                print(aux.highlight(f"GENOME: "), genome)
            else:
                print(f"No genome saved, since more than 1 line is allowed (required: 1 task x phase / 1 path x order).")

            # Add individual.
            self.pop['modelling_case'].append(self.modelling_case)
            self.pop['Ts'].append(self.Ts)
            self.pop['with_product_alloc'].append(self.model_with_product_alloc)
            self.pop['optimizations_cnt'].append(self.optimizations_cnt)
            self.pop['timespan'].append(self.timespan)
            self.pop['Gids'].append(copy.deepcopy(self.Gid))
            self.pop['Gs'].append(copy.deepcopy(self.G))
            self.pop['node2level'].append(self.node2level)
            self.pop['nodes_use_cnt'].append(copy.deepcopy(self.nodes_use_cnt))
            self.pop['activity'].append(copy.deepcopy(self.activity))
            self.pop['orders'].append(self.og_orders.copy() if self.modelling_case != 3 else range(10))
            self.pop['lines'].append(self.lines.copy())
            self.pop['stores'].append(copy.deepcopy(self.stores))
            self.pop['debugging'].append(debug_strs)
            self.pop['task2path_bools'].append(copy.deepcopy(self.task2path_bools))
            self.pop['solver'].append(solver_str)
            self.pop['model'].append(copy.deepcopy(self.model.Proto()))
            self.pop['S2k2t'].append(None)
            self.pop['runtime'].append(time.time() - self.relative_start)
            self.pop['timeout'].append(self.solver_timeout_s)
            self.pop['tasks'].append(solved_tasks)
            self.pop['t2bools'].append(copy.deepcopy(self.t2bools))
            self.pop['S2changes'].append(copy.deepcopy(self.S2changes))
            self.pop['S2products'].append(copy.deepcopy(self.S2products))
            self.pop['paths'].append(self.paths.copy())
            self.pop['report'].append(self.report.copy())
            self.pop['weights'].append(dict(self.weights))
            self.pop['norm_factors'].append({
                'norm_factor':    self.norm_factor,
                'makespan_norm':  self.makespan_norm,
                'max_starts':     self.max_starts_sum,
                'max_speeds':     self.max_speeds_sum,
                'max_cost':       self.max_total_cost,
                'max_q':          self.max_q_sum_obj,
                'max_freshness':  self.max_freshness_sum,
                'max_quantity':   self.max_quantity_sum,
            })
            
            if self.hard_timespan_flag: save_output(self)
            
        # Build a database with interesting info to display a summary at the end of all the equivalent groups optimizations.
        if self.run_id is None:
            self.run_id = f"{self.session_name} {time.strftime('%Y-%m-%d %H:%M:%S')}"
        df = pd.DataFrame({'run_id': self.run_id,
                        'Timestamp': time.strftime('%d/%m/%y-%H:%M:%S'),
                        'Solver': solver_str,
                        'Time str': time_str,
                        'runtime_s': solving_time,
                        'timeout': self.solver_timeout_s,
                        'modelling_time': modelling_time,
                        'FB': f"{'OPT' if feedback == cp_model.OPTIMAL else ('FEAS' if feedback == cp_model.FEASIBLE else feedback)}",
                        'Index': f"{index}",
                        'Paths reduction': f"{len(self.paths['path'].unique())}->{len(aux.get_x_dict_values(self.O2P_sol)) if self.O2P_sol is not None else ' ?'}",
                        'NOV method': 0 if isinstance(solver, str) else self.built_in_nov,
                        'With products alloc': self.model_with_product_alloc,
                        'Debugging': self.debugging_flag,
                        'Ascending Q': self.ascending_q_bool,
                        'Paths Opt.': self.paths_optimization_flag,
                        'Paths limit': self.paths_limit,
                        'Distributing': self.distribute_production,
                        'KBFBA': f"{self.kbfba_flag}",
                        'Blocking tasks': self.blocking_tasks,
                        'Only 1 line': self.n_allowed_lines,
                        'Informed lot streaming': self.informed_lot_streaming_flag,
                        'automatic_mode': self.automatic_mode,
                        'modelling_case': self.modelling_case,
                        'live_fix': self.live_fix_flag,
                        'min_buff_q': self.min_buff_q,
                        'seed': getattr(self, 'random_seed', None),
                        'Ts': self.Ts,
                        'Timespan': self.timespan*self.Ts,
                        'Weights': str(list(self.weights.values())),
                        '# total orders': f"{len(solved_tasks[0 < solved_tasks['quantity']]['order_id'].unique())}/{len(self.og_orders.index)}" if feedback != self.no_sol_str else -1,
                        '# curr orders': self.curr_orders.shape[0],
                        '# tasks': len(self.tasks),
                        '# continuous vars': self.continuous_cnt,
                        '# boolean vars': self.boolean_cnt,
                        '# constraints': self.constr_cnt,
                        'Makespan': f"{(max(solved_tasks['end']) - min(solved_tasks['start'])) * self.Ts}" if feedback != self.no_sol_str else -1,
                        'Curr Makespan': f"{solver.Value(self.terms[0])//self.makespan_norm*self.Ts}" if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[0]*self.Ts if feedback != self.no_sol_str else -1),
                        'Cost': str(solver.Value(self.terms[1])) if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[1] if feedback != self.no_sol_str else None),
                        'Freshness': str(solver.Value(self.terms[2])) if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[2] if feedback != self.no_sol_str else None),
                        'Total_freshness': sum(self.curr_orders['delivery'])*self.Ts if feedback != self.no_sol_str else -1,
                        'LinesObj': str(solver.Value(self.terms[3])) if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[3] if feedback != self.no_sol_str else None),
                        'Starts': str(solver.Value(self.terms[4])) if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[4] if feedback != self.no_sol_str else None),
                        'Quantities': str(solver.Value(self.terms[5])) if not isinstance(solver, str) and feedback != self.no_sol_str else (self.terms[5] if feedback != self.no_sol_str else None),
                        'Curr_quantities': sum(self.curr_orders['quantity']) if feedback != self.no_sol_str else -1,
                        'Objective': solver.Value(self.full_objective) if not isinstance(solver, str) and feedback != self.no_sol_str else (f"{weighted_objective(self)}" if feedback != self.no_sol_str else None),
                        'Stores': f"{sum([1 for node in aux.get_x_dict_values(self.activity) if 'S' in node]) if feedback != self.no_sol_str and self.modelling_case not in [0, 3] else -1}",
                        'Lines': f"{sum([1 for node in aux.get_x_dict_values(self.activity) if 'L' in node]) if feedback != self.no_sol_str and self.modelling_case not in [0, 3] else -1}",
                        'Clean': (True if not len(self.target_stores) else False) if feedback != self.no_sol_str and self.modelling_case not in [0, 3] else -1,
                        'quantity_raw':      solver.Value(self.quantity_sum)    if not isinstance(solver, str) and feedback != self.no_sol_str else None,
                        'speeds_raw':        solver.Value(self.speeds_sum)      if not isinstance(solver, str) and feedback != self.no_sol_str else None,
                        'cost_raw':          solver.Value(self.total_cost)      if not isinstance(solver, str) and feedback != self.no_sol_str else None,
                        'active_tasks_raw':  solver.Value(self.active_tasks_sum)  if not isinstance(solver, str) and feedback != self.no_sol_str else None,
                        'active_starts_raw': solver.Value(self.active_starts_sum) if not isinstance(solver, str) and feedback != self.no_sol_str else None,
                        'norm_factor':       self.norm_factor,
                        'makespan_norm':     self.makespan_norm,
                        'max_total_cost':    self.max_total_cost,
                        'max_q_sum':         self.max_q_sum_obj,
                        'max_freshness_sum': self.max_freshness_sum,
                        'max_quantity_sum':  self.max_quantity_sum,
                        'Factory': self.fac_name,
                        'OrderID': str([f"{order[1]['request']};{order[1]['delivery']};{order[1]['product']};{order[1]['quantity']}" for order in self.curr_orders.iterrows()]),
                        'Machine': platform.uname().node},
                        index=[index])
        
        filtered_df = df[['Index', 'Solver', 'Time str', 'FB', 'Ts', 'Weights', 'norm_factor',
                          'Makespan', 'Curr Makespan', 'quantity_raw', 'speeds_raw', 'cost_raw',
                          'active_tasks_raw', 'LinesObj', 'Starts',
                          'Quantities', 'Cost', 'Freshness',
                          'Paths limit', 'Only 1 line', 'Informed lot streaming', 'Timespan',
                          '# curr orders', '# total orders', '# boolean vars', '# continuous vars', '# constraints', 'Objective']]
        self.sols_db = pd.concat([self.sols_db, filtered_df])
        os.makedirs(os.path.dirname(self.results_db) or '.', exist_ok=True)
        con = sqlite3.connect(self.results_db)
        try:
            df.to_sql('solutions', con, if_exists='append', index=False)  # missing values stored as NULL
        finally:
            con.close()


    def click_callback(self, event_data):  # Callback function for the interactive products' graphs plots.
        index = self.showing_index
        stores2plot = set()
        clicked_nodes = []
        activity = self.pop['activity'][index]
        active_nodes = set()
        for sett in activity.values():
            active_nodes |= sett
        self_tasks = self.pop['tasks'][index]
        # active_store_indxs = [int(node.split('S')[1]) for node in active_nodes if 'S' in node]
        G_pos = self.pop['Gs'][index].pos
        margin = 0.2
        for node in active_nodes:
            if node in G_pos.keys() and G_pos[node][0]-margin < event_data.xdata < G_pos[node][0]+margin and G_pos[node][1]-margin < event_data.ydata < G_pos[node][1]+margin:
                if 'S' in node:
                    stores2plot.add(node)
                    clicked_nodes.append(node)
                elif 'L' in node:
                    clicked_nodes.append(node)
                    line_indx = int(node.split('L')[1])
                    for store_indx in self.og_lines.loc[line_indx]['in_stores'].split(self.separator)+self.og_lines.loc[line_indx]['out_stores'].split(self.separator):
                        if store_indx != '': stores2plot.add(f"S{store_indx}")

        aux.timed_print(Fore.CYAN + f"{clicked_nodes} clicked." + Style.RESET_ALL)
        if len(stores2plot):
            ax = plot_stores(self, stores2plot, True)
            plt.subplots_adjust(hspace=0.4)
            plt.show()
        else:
            aux.timed_print(Fore.CYAN + f"No active nodes clicked for sol {index}." + Style.RESET_ALL)

    def eps_h(self):
        """Horizon slack eps_h in slots at the current Ts (self.horizon_slack: int, or {Ts: slots}; Ts not listed: 5)."""
        v = self.horizon_slack
        if isinstance(v, dict):
            return int(v.get(self.Ts, v.get(str(self.Ts), 5)))
        return int(v)

    def warn(self, warning):
        s = f"{Fore.YELLOW}{time.strftime('%H:%M:%S')}> WARNING: {warning}{Style.RESET_ALL}"
        print(f"\n{s}")

    def problem_found(self, problem):
        s = f"{Fore.RED}{time.strftime('%H:%M:%S')}> ERROR: {problem}{Style.RESET_ALL}"
        print(s)
        self.problems.append(s)

    def fitness_func(self, pygad, solution, sol_indx):  # Fitness function for the GA.
        if self.last_completed_gen != self.ga_model.generations_completed:
            self.last_completed_gen = self.ga_model.generations_completed
            print(f"{self.ga_model.generations_completed}.", end='')
        penalty = 100
        total_penalty = 0
        task_rows = []  # one dict per task; the DataFrame is built once after the loop
        stores2check = set()

        # Light stand-in of each store the genome touches: only the fields simulate_store reads, with
        # copies of the task lists, so the original stores are not modified (was a deep copy of all).
        sim_stores = {}

        def sim_store(indx):
            if indx not in sim_stores:
                s = self.stores[indx]
                sim_stores[indx] = types.SimpleNamespace(id=s.id, max=s.max, initial_stock=s.initial_stock,
                                                         initial_product=s.initial_product,
                                                         in_tasks=list(s.in_tasks), out_tasks=list(s.out_tasks))
            return sim_stores[indx]

        # Penalty for the tasks sequence.
        cnt = 0
        nov = collections.defaultdict(list)
        path_ids_per_order = []  # parallel to self.orders_ref, for per-path bookkeeping below
        for order_id in self.orders_ref:
            order = self.og_orders.loc[order_id]
            product = order['product']

            # path_id
            path_id = int(solution[cnt])
            cnt += 1
            path_ids_per_order.append(path_id)

            if path_id not in self.paths[self.paths['product'] == product].index:
                return -10**12

            path_row = self.paths.loc[path_id]
            lines_path = [int(j) for j in path_row['lines_path'].split(self.separator)]
            stores_path = [int(j) for j in path_row['stores_path'].split(self.separator)]
            for phase_indx, phase in enumerate(aux.get_phases(self.formulas[product])):
                # task start
                task_id = len(task_rows)
                if phase_indx and solution[cnt] < solution[cnt-1]:
                    total_penalty += penalty*10
                
                dur, speed = self._dur_speed(order_id, phase_indx, path_id)  # follow the line of the path (fix_schedule_ga)
                line_indx = lines_path[phase_indx]
                nov[line_indx].append((solution[cnt], solution[cnt]+dur))
                
                in_store_indx = stores_path[phase_indx]
                stores2check.add(in_store_indx)
                
                out_store_indx = None
                if phase_indx+1 < len(stores_path):
                    out_store_indx = stores_path[phase_indx+1]
                    stores2check.add(out_store_indx)

                # Add I/O tasks to stores.
                sim_store(in_store_indx).out_tasks.append(task_id)
                if out_store_indx is not None:
                    sim_store(out_store_indx).in_tasks.append(task_id)

                # Task row (same columns as before).
                task_rows.append({'node': f"L{line_indx}",
                                        'og_line': None,
                                        'process': phase[0],
                                        'order_id': order_id,
                                        'product': product,
                                        'path_id': path_id,
                                        'phase_indx': phase_indx,
                                        'start': int(solution[cnt]),
                                        'end': int(solution[cnt]+dur),
                                        'duration': dur,
                                        'speed': speed,
                                        'quantity': int(speed*dur),
                                        'in_store': in_store_indx,
                                        'out_store': out_store_indx,
                                        'bool': None,
                                        'int': None})

                cnt += 1
        curr_tasks = pd.DataFrame(task_rows)  # index 0..n-1 = task_id, as with the former concat

        # Storage feasibility: CONTINUOUS penalty by violation MAGNITUDE (units over capacity,
        # units of negative stock, timesteps with product mixing), so an 'almost feasible' buffer
        # profile scores better than a 'very infeasible' one and the GA has a slope to climb.
        # Evaluated only when phase ordering already holds (total_penalty still 0 here).
        if not total_penalty:
            for store_indx in stores2check:
                store = sim_stores[store_indx]
                sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, store_indx, store, curr_tasks, False)
                over = sum(v - store.max for v in sequence if v > store.max)   # units above capacity
                under = sum(-v for v in sequence if v < 0)                     # units of negative stock
                mixes = sum(1 for ps in P_sequence if len(ps) > 1)            # timesteps with mixed products
                total_penalty += over + under + penalty * mixes
            if total_penalty == 0:
                print(Back.GREEN + Fore.BLACK + F"OK STORES" + Style.RESET_ALL, end=' ')

        # Line no-overlap: CONTINUOUS penalty by total overlap LENGTH (not pair count), again to
        # give the search a smooth gradient instead of flat steps.
        nov_fb = check_overlapping(nov)
        overlap_len = 0
        for pairs in nov_fb.values():
            for (s1, e1), (s2, e2) in pairs:   # check_overlapping start-sorts intervals, so s2 >= s1
                overlap_len += min(e1, e2) - s2
        if overlap_len:
            total_penalty += penalty * overlap_len
        else:
            print(Back.CYAN + F"OK LINES" + Style.RESET_ALL, end=' ')

        total_penalty = int(total_penalty)

        # Per-path conflict bookkeeping for the path-mutation operator in fix_schedule_ga.
        path_score = getattr(self, '_path_score', None)
        if path_score is not None:
            for oid, pid in zip(self.orders_ref, path_ids_per_order):
                stat = path_score[oid][pid]
                stat[0] += 1
                stat[1] += total_penalty

        makespan = int(max(curr_tasks['end']))
        if total_penalty == 0:
            self.GA_sols.append(solution)
            print(Back.GREEN + Fore.BLACK + f"Feasible solution (makespan={makespan})" + Style.RESET_ALL)
            return -makespan

        # Feasibility-dominance: every infeasible solution scores strictly below every feasible one
        # (10**9 >> any plausible makespan). The continuous total_penalty now ranks infeasibles by
        # how close they are to feasibility, giving the GA a smooth gradient to follow.
        return -(10**9 + total_penalty + makespan)
