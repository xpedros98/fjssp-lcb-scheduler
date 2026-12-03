"""HIH (Method 0): greedy insertion of whole orders, shared with the AHA repair (validate/fix_schedule_quick.py).

For every order (in hih_order), every admitted path is checked by check_path_feasibility:
fastest admissible speed per stage, earliest start respecting precedence and machine gaps,
re-simulation of the input/output buffers (delaying a stage while its output buffer is busy).
The path that finishes earliest is committed. Upstream stages may produce slightly more than the
next stage consumes (whole slots at full speed); that difference is removed from the next stage's
input buffer by a residue-removal (REM) task right after that stage ends (removing_flag).
"""
import time
import collections
import pandas as pd
from colorama import Fore, Back, Style
from src.classes.schedulerClass2_methods.pre_processing.paths.cpf import check_path_feasibility
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.cp.add_remove_task import add_remove_task
from src import auxiliar as aux


def hih_order(self, orders):
    """Orders in HIH insertion order: by quantity (then product) or by product (then quantity)."""
    if self.hih_sort == 'quantity':
        return orders.sort_values(by=['quantity', 'product'], ascending=[self.ascending_q_bool, False])
    return orders.sort_values(by=['product', 'quantity'], ascending=[self.ascending_q_bool, self.ascending_q_bool])


def _update_store(self, store_indx):
    store = self.stores[store_indx]
    sequence, P_sequence, _, conflicts_dict = simulate_store(self, store_indx, store, self.tasks)
    store.buff_sequence = sequence
    store.P_sequence = P_sequence
    return conflicts_dict['conflicts']


def insert_order(self, order_id, order, tag):
    """Insert one order on its earliest-finishing admitted path. Returns (path_id or None, paths checked)."""
    print(f"{Fore.MAGENTA}O{order_id}:{Style.RESET_ALL}")
    product = order['product']
    delivery = order['delivery']

    min_end = self.large_limit
    min_path_id = None
    min_speeds, min_ds, min_starts = [], [], []
    paths_cnt = 0
    i2excludedS = collections.defaultdict(set)  # Stores already found infeasible at a path position.
    for path_id in self.O2P_sol[order_id]:
        path = self.paths.loc[path_id]['path'].split(self.separator)
        if not sum([(1 if i < len(path) and 'S' in path[i] and int(path[i].split('S')[1]) in i2excludedS[i] else 0) for i in i2excludedS.keys()]):
            feasible, line_end, path_id, speeds, ds, i2excludedS, starts = check_path_feasibility(self, order, order_id, path_id, i2excludedS, self.tasks.copy())
            paths_cnt += 1
            if feasible and line_end < min_end:
                min_end, min_path_id = line_end, path_id
                min_speeds, min_ds, min_starts = speeds, ds, starts
                print(Fore.CYAN + f"{min_path_id}: Mk={min_end}" + Style.RESET_ALL)
            elif feasible:
                print('.', end='')

    if min_path_id is None:
        print(Fore.BLACK + Back.RED + f"O{order_id}: no feasible path." + Style.RESET_ALL)
        return None, paths_cnt

    path = self.paths.loc[min_path_id]['path'].split(self.separator)
    line_i = -1
    for path_i, node in enumerate(path):
        if 'L' not in node:
            continue
        line_i += 1
        speed, d = min_speeds[line_i], min_ds[line_i]
        line = self.og_lines.loc[int(node.split('L')[1])]
        line_start = min_starts[line_i]
        line_end = line_start + d
        in_store_indx = int(path[path_i - 1].split('S')[1])
        out_store_indx = int(path[path_i + 1].split('S')[1]) if path_i + 2 < len(path) else None  # last stage: no output buffer

        # Objective terms.
        self.total_cost += d * line['cost']
        self.start_del_diffs += delivery - line_start
        self.starts_sum += line_start
        self.speeds_sum += speed
        self.max_starts_sum += delivery
        self.max_speeds_sum += line['speed']

        task_id = self.tasks.shape[0]
        self.stores[in_store_indx].out_tasks.append(task_id)
        if out_store_indx is not None:
            self.stores[out_store_indx].in_tasks.append(task_id)
        line_task = pd.DataFrame({'node': node, 'og_line': None, 'process': line['process'], 'order_id': order_id,
                                  'product': product, 'path_id': min_path_id, 'phase_indx': line_i,
                                  'start': line_start, 'end': line_end, 'duration': d, 'speed': speed,
                                  'quantity': int(d * speed), 'in_store': in_store_indx, 'out_store': out_store_indx,
                                  'bool': None, 'int': None}, index=[task_id])
        self.tasks = pd.concat([self.tasks, line_task])

        # Re-simulate the buffers this stage touches (only those it touches).
        conflicts = set(_update_store(self, in_store_indx))
        if out_store_indx is not None:
            conflicts |= set(_update_store(self, out_store_indx))
        if conflicts:
            self.problem_found(f"{tag}: {len(conflicts)} conflictive tasks around S{in_store_indx}/S{out_store_indx} for O{order_id} with path {min_path_id}")

        # Residue: the previous stage produced more than this stage consumes; remove the difference
        # from this stage's input buffer right after this stage ends.
        if self.removing_flag and line_i:
            diff = min_speeds[line_i - 1] * min_ds[line_i - 1] - speed * d
            if 0 < diff:
                task_id = self.tasks.shape[0]
                self.tasks, rem_start, _ = add_remove_task(self, self.tasks, task_id, in_store_indx, diff, line_end,
                                                           order_id, product, min_path_id, line_i, d=1, overflow='allow')
                print(Fore.RED + Back.CYAN + f"Removed {diff} from S{in_store_indx} at k={rem_start}" + Style.RESET_ALL)
                if _update_store(self, in_store_indx):
                    self.problem_found(f"{tag}: residue removal of O{order_id} creates conflicts in S{in_store_indx}")
    print(Fore.BLACK + Back.GREEN + f"Min end={min_end} ; {min_path_id}: {self.paths.loc[min_path_id]['path']}" + Style.RESET_ALL)
    return min_path_id, paths_cnt


def commit_heuristic(self, solver_name, status, t0):
    """Fill the six objective terms of the heuristic schedule (raw values) and add it to the population."""
    act = self.tasks[(0 < self.tasks['quantity']) & (self.tasks['process'] != self.remove_process)] if len(self.tasks.index) else self.tasks
    if not len(act.index):
        self.increase_pop(solver_name, [], self.no_sol_str, 0, time.time() - t0)
        return
    self.makespan = int(act['end'].max() - act['start'].min())  # production span (REM tasks excluded)
    if self.timespan < act['end'].max():
        self.warn(f"{solver_name} returns a schedule ending after the horizon ({act['end'].max()} > {self.timespan}).")
    self.terms = [self.makespan, self.total_cost, self.start_del_diffs, int(len(act.index)), self.starts_sum, int(act['quantity'].sum())]
    from src.classes.schedulerClass2_methods.cp.buffer_dynamics import weighted_objective
    self.full_objective = weighted_objective(self)
    self.last_sols_num = 1
    self.increase_pop(solver_name, [], status, 0, time.time() - t0)


def quick_schedule(self):  # HIH: insert every current order, as early and fast as possible.
    t0 = time.time()
    self.reset_tasks()
    paths_cnt = 0
    placed = 0
    for order_id, order in hih_order(self, self.curr_orders).iterrows():
        path_id, n = insert_order(self, order_id, order, 'HIH')
        paths_cnt += n
        placed += path_id is not None
    aux.timed_print(f"HIH: scheduled_orders={placed}/{len(self.curr_orders.index)} ; iterated_paths={paths_cnt}/{len(self.paths.index)}")
    if placed < len(self.curr_orders.index):
        self.warn(f"HIH could not place {len(self.curr_orders.index) - placed} orders.")
    name = "QUICK" if not self.repeat_opt_HIH else "HIH"
    commit_heuristic(self, name, f" FEAS {placed}/{len(self.curr_orders.index)}" if placed == len(self.curr_orders.index)
                     else f" INCOMPLETE {placed}/{len(self.curr_orders.index)}", t0)
    if self.repeat_opt_HIH:
        self.repeat_opt_HIH = False  # After saving it as solver="HIH", the identifier used to keep its tasks for next iterations.
