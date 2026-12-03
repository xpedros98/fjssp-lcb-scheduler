import pandas as pd
import collections
from ortools.sat.python import cp_model
from colorama import Fore, Back, Style
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.do_feedback import do_feedback

def save_path(self, order_id, path_id):
    self.O2P_sol[order_id].append(path_id)
    path = self.paths.loc[path_id]['path'].split(self.separator)
    self.paths.at[path_id, 'using_bool'] = 1
    caps = []
    for node in path:
        self.nodes_use_cnt[node] += 1
        
        if 'L' in node:
            line_indx = int(node.split('L')[1])
            caps.append(self.og_lines.loc[line_indx]['speed'])
        else:
            store_indx = int(node.split('S')[1])
            caps.append(self.stores[store_indx].max)
            # caps.append((self.stores[store_indx].initial_product, self.stores[store_indx].initial_stock, self.stores[store_indx].max))

    # print(path)
    # print(aux.highlight(caps))

def save_limited_paths(self):  # Save limited paths.
    cnt = 0
    for order_id, order in self.og_orders.iterrows():
        # print(f"{Fore.LIGHTBLUE_EX}O{order_id}:{Style.RESET_ALL}")
        product = order['product']
        cnt2 = 0
        for path_id in self.paths[self.paths['product'] == product].sort_values(by=['full_q_makespan', 'min_capacity'], ascending=[True, False]).index:
            cnt2 += 1
            if cnt2 <= self.paths_limit:
                save_path(self, order_id, path_id)
        cnt += cnt2
        if not cnt2:
            self.problem_found(f"no path for O{order_id} ({product}).")
    
    # Show winner paths.
    aux.timed_print(f"Paths limited to: {aux.highlight(self.paths_limit)} x Product (#paths={len(aux.get_x_dict_values(self.O2P_sol))}/{cnt}).")

def save_all_paths(self):  # Save limited paths.
    cnt = 0
    for order_id, order in self.og_orders.iterrows():
        product = order['product']
        cnt2 = 0
        for path_id in self.paths[self.paths['product'] == product].sort_values(by=['full_q_makespan', 'min_capacity'], ascending=[True, False]).index:
            save_path(self, order_id, path_id)
            cnt2 += 1
        if not cnt2:
            self.problem_found(f"no path for O{order_id} ({product}).")
        cnt += cnt2
    
    # Show winner paths.
    aux.timed_print(f"Saved {len(aux.get_all_dict_values(self.O2P_sol))}=?{cnt}.")

def path_pruning(self):
    # Initialize the variables to determine (redundant?).
    self.paths['using_bool'] = 0
    self.nodes_use_cnt = {node: 0 for node in list(self.G.graph.nodes)}
    self.O2P_sol = collections.defaultdict(list)
    
    # Load available paths and nodes.
    if self.paths_optimization_flag:  # Optimize paths for each product.
        for product in self.P2color.keys():
            model = cp_model.CpModel()
            node2ints = collections.defaultdict(list)
            path2bool = {}
            node2bool = {}
            for path_id, path_row in self.paths[self.paths['product'] == product].iterrows():
                path2bool[path_id] = model.NewBoolVar(f"bool_P{path_id}")
                for node in path_row['path'].split(self.separator):
                    if node not in list(node2bool.keys()):
                        node2bool[node] = model.NewBoolVar(f"bool_{node}")
                    curr_int = model.NewIntVar(0, 1, f"i_{node}_{path_id}")
                    node2ints[node].append(curr_int)
                    model.Add(curr_int == 1).OnlyEnforceIf(path2bool[path_id])
                    model.Add(curr_int == 0).OnlyEnforceIf(path2bool[path_id].Not())

            for node in node2bool.keys():
                model.Add(0 < sum(node2ints[node])).OnlyEnforceIf(node2bool[node])
                model.Add(0 == sum(node2ints[node])).OnlyEnforceIf(node2bool[node].Not())

            model.Add(0 < sum(path2bool.values()))
            model.Add(sum(path2bool.values()) <= self.paths_limit)
        
            if self.distribute_production:
                model.Maximize(sum(node2bool.values()))
            else:
                model.Minimize(sum(node2bool.values()))

            self.solver = cp_model.CpSolver()
            self.solver.parameters.num_search_workers = self.workers_num
            self.solver.parameters.search_branching = cp_model.FIXED_SEARCH
            if getattr(self, 'random_seed', None) is not None:  # reproducible sub-solver
                self.solver.parameters.random_seed = int(self.random_seed)
            # self.solver.parameters.log_search_progress = True

            # Set a timeout for the solver, or warns if deactivated.
            if 0 < self.solver_timeout_s:
                self.solver.parameters.max_time_in_seconds = int(self.solver_timeout_s)
                print(Fore.LIGHTYELLOW_EX + f" Timeout: {aux.time_corrector(self.solver_timeout_s)}" + Style.RESET_ALL,
                    end='')
            else:
                print(Fore.YELLOW + ' WARNING: timeout deactivated!' + Style.RESET_ALL, end='')

            # Solve the model and do feedback.
            feedback = self.solver.Solve(model)
            do_feedback(self, feedback)

            # Get feedback about the model.
            validation = model.Validate()
            if validation:
                aux.timed_print(Fore.LIGHTYELLOW_EX + 'VALIDATION:\n' + validation + Style.RESET_ALL)

            # Do feedback if the solution is feasible.
            if feedback in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
                for path_id, path_row in self.paths.iterrows():
                    if path_id in path2bool.keys():
                        if self.solver.Value(path2bool[path_id]):
                            product = path_row['product']
                            for order_id, order in self.og_orders[self.og_orders['product'] == product].iterrows():
                                save_path(self, order_id, path_id)

                print(f"\nOBJ (#paths) = {self.solver.Value(sum(path2bool.values()))}/{len(path2bool.keys())}")
                print(f"\nOBJ (#nodes) = {self.solver.Value(sum(node2bool.values()))}/{len(node2bool.keys())}")
    else:  # Get paths in a pseudo-random way.
        save_limited_paths(self)
