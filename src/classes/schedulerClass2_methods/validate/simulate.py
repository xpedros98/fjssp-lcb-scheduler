import pandas as pd
from colorama import Fore, Back, Style
import collections
import psutil
import os
import numpy as np
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.add_remove_task import add_remove_task

def simulate_solution(self, solved_tasks, is_buff_seq_var, derive_removals=True):
    aux.timed_print(f"Simulating...")

    # print(f"BEFORE SIMULATING:\n{solved_tasks}")

    # Remove remaining stock from buffers (not when the model drained the residues itself: mode 9).
    if self.removing_flag and self.modelling_case != 3 and derive_removals:
        for order_id in solved_tasks['order_id'].unique():
            product = self.og_orders.loc[order_id]['product']
            path_ids = solved_tasks[(solved_tasks['order_id'] == order_id) & (0 < solved_tasks['quantity'])]['path_id'].unique()
            for path_id in path_ids:
                # A chain that already has a residue removal (e.g. a committed chain re-expressed by
                # update_Ts) is complete: never add a second one. The task-count test below could
                # match by coincidence on chains whose later stages are inactive.
                if ((solved_tasks['order_id'] == order_id) & (solved_tasks['path_id'] == path_id) &
                        (solved_tasks['process'] == self.remove_process) & (0 < solved_tasks['quantity'])).any():
                    continue
                path_row = self.paths.loc[path_id]
                stores_path = path_row['stores_path'].split(self.separator)
                # Quantities and ends indexed by phase. A chain may be partial: the CP model does not tie the
                # phases of a path together, and committed chains keep only their active (q > 0) tasks. Inactive
                # phases count as 0, so a partial chain gets the same residue removal as a complete one (before,
                # such chains were skipped and their residue blocked the buffer for the rest of the horizon).
                chain = solved_tasks[(solved_tasks['order_id'] == order_id) & (solved_tasks['path_id'] == path_id) &
                                     (solved_tasks['process'] != self.remove_process) & (0 < solved_tasks['quantity'])]
                qs = [0] * len(stores_path)
                end_times = [None] * len(stores_path)
                for _, task2 in chain.iterrows():
                    phase = int(task2['phase_indx'])
                    if phase < len(stores_path):
                        qs[phase] += int(task2['quantity'])
                        end_times[phase] = int(task2['end']) if end_times[phase] is None else max(end_times[phase], int(task2['end']))
                    else:
                        self.warn(f"path {path_id} for O{order_id}: phase {phase} outside stores path {stores_path}.")
                for i, store_indx_str in enumerate(stores_path):
                    store_indx = int(store_indx_str)
                    if i and qs[i] < qs[i-1]:  # equivalent = if store_indx not in aux.get_x_dict_values(self.P2initial_stores):
                        diff = qs[i-1]-qs[i]

                        # Removal one slot after the task; the helper avoids overlap on self.remove_node.
                        # 'allow' keeps it even past the horizon (as HIH/AHA/update_Ts do): with a small horizon
                        # slack eps_h a task may end at t^d, and a skipped removal leaves the residue in the
                        # store, blocking later sub-models. No clamp to timespan-1: it would start the removal
                        # before the task ends.
                        line_start = end_times[i-1]+1
                        task_id = max([*solved_tasks.index, *self.tasks.index, -1]) + 1
                        solved_tasks, line_start, line_end = add_remove_task(self, solved_tasks, task_id, store_indx, diff, line_start,
                                                                            order_id, product, path_id, i-1, d=1, overflow='allow')
                        if line_end is None:
                            continue
                        print(Fore.RED + Back.CYAN + f"Remove {diff} from S{store_indx} at {line_start}" + Style.RESET_ALL)

    # Print memory usage.
    # snapshot = tracemalloc.take_snapshot()
    # top_stats = snapshot.statistics('lineno')
    # print()
    # print(aux.highlight(" · Top lines memory usage ·"))
    # for stat in top_stats[:30]:
    #     print(stat)
    # max_ti = max(solved_tasks['end'])

    # Simulate planning.
    self.activity = collections.defaultdict(set)
    s = ' '
    for store_indx, store in enumerate(self.stores):
        sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, store_indx, store, solved_tasks)
        if len(conflicts_dict['conflicts']):
            if self.solver_fb:  # Gated debug dump: store + offending tasks (held/new) when a conflict is recorded.
                bad = sorted(conflicts_dict['conflicts'])
                viol_k = [k for k in range(len(sequence)) if sequence[k] < 0 or store.max < sequence[k]]
                print(Fore.LIGHTRED_EX + f"[CONFLICT] S{store.id}/{store_indx} init={store.initial_stock} max={store.max} "
                      f"viol_k={viol_k[:12]} ({'MISSING' if any(sequence[k] < 0 for k in viol_k) else ''}"
                      f"{'OVERSTOCK' if any(store.max < sequence[k] for k in viol_k) else ''})" + Style.RESET_ALL)
                if viol_k:
                    k0 = max(0, viol_k[0] - 2); k1 = min(len(sequence) - 1, viol_k[-1] + 2)
                    print(f"  seq[{k0}..{k1}]={sequence[k0:k1 + 1]}")
                _cols = ['node', 'process', 'order_id', 'product', 'phase_indx', 'start', 'end', 'duration', 'speed', 'quantity', 'in_store', 'out_store']
                _present = [t for t in bad if t in solved_tasks.index]
                _dump = solved_tasks.loc[_present, _cols].copy()
                _dump['held'] = [oid not in self.curr_orders.index for oid in _dump['order_id']]
                print(_dump.to_string())
            conflicts_dict['conflicts'] |= self.report['conflicts']
            self.report |= conflicts_dict

        if self.modelling_case in [1, 2] and len(store.buff_sequence) and is_buff_seq_var:
            s = ' & parsing '
            for x in store.buff_sequence:
                if type(x) not in [int, np.int64]:
                    S_indx_k = str(x).split('x_S')[1].split('_')
                    store_indx = int(S_indx_k[0])
                    k = int(S_indx_k[1])
                    if k <= self.timespan and store_indx < len(self.stores):
                        store.buff_sequence[k] = self.solver.Value(x)
                        if store.buff_sequence[k] != sequence[k] and sequence[k]:
                            self.warn(f"inconsistent seq. in S{store_indx} at k={k}: {store.buff_sequence[k]} != {sequence[k]}")
                    else:
                        self.warn(f"parsing: inconsistent {x}<?{len(self.stores)} and {k}<?{self.timespan}")
            
    # print(aux.highlight(f"{self.blankspaces} -> Memory usage: {psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2:.2f} MB"))
    if len(self.report): print(aux.highlight(f"{self.report}"))

    aux.timed_print(f"Simulation{s}done.")
    
    return solved_tasks

def simulate_store(self, store_indx, store, solved_tasks, verbose_flag=True):
    timespan = max(self.timespan, max(solved_tasks['end'])+2)
    sequence = [0] * (timespan + 1)  # index timespan used by the CP comparison below
    P_sequence = [[] for k in range(timespan+1)]  # '[[]] * timespan' not working.
    t_sequence = [[] for k in range(timespan+1)]  # '[[]] * timespan' not working.
    for task_id in store.in_tasks:
        if task_id not in solved_tasks.index:
            # self.warn(f"t{task_id} not found in solved tasks for S{store_indx} in_tasks (it probably has quantity=0).")
            continue
        task = solved_tasks.loc[task_id]
        if task['out_store'] == store_indx:
            order_id = task['order_id']
            order = self.og_orders.loc[order_id]
            product = order['product']
            if self.modelling_case != 3 and task['duration'] and task['quantity']:
                self.activity[product].add(task['node'])
                self.activity[product].add(f"S{task['in_store']}")
                
                speed = task['speed']
                for k in range(task['duration']):
                    ti = task['start'] + k + 1
                    if ti < timespan:
                        sequence[ti] += speed
                        P_sequence[ti].append(product)
                        t_sequence[ti].append(task_id)
                    else:
                        self.warn(f"Task t{task_id} exceeds timespan at ti={ti} (start={task['start']}, dur={task['duration']}).")
        else:
            self.warn(f"Inconsistent in store for t{task_id} & S{store_indx}\n{task.to_frame().T}")
                
    for task_id in store.out_tasks:
        if task_id not in solved_tasks.index:
            # self.warn(f"t{task_id} not found in solved tasks for S{store_indx} out_tasks (it probably has quantity=0).")
            continue
        task = solved_tasks.loc[task_id]
        if task['in_store'] == store_indx:
            order_id = task['order_id']
            order = self.og_orders.loc[order_id]
            product = order['product']
            if self.modelling_case == 3:
                pass
            else:
                if task['duration'] and task['quantity']:
                    self.activity[product].add(task['node'])
                    if task['process'] not in [self.pick_up_process, self.remove_process]: self.activity[product].add(f"S{task['out_store']}")
                    
                    speed = task['speed']
                    for k in range(task['duration']):
                        ti = task['start'] + k + 1
                        if ti < timespan:
                            sequence[ti] -= speed
                            P_sequence[ti].append(product)
                            t_sequence[ti].append(task_id)
                        else:
                            self.warn(f"Task t{task_id} exceeds timespan at ti={ti} (start={task['start']}, dur={task['duration']}).")
        elif task['process'] not in [self.pick_up_process, self.remove_process]:
            self.warn(f"Inconsistent out store for t{task_id} & S{store_indx}\n{task.to_frame().T}")

    # Perform the succeeding sum.
    sequence[0] = store.initial_stock
    if store.initial_stock:
        P_sequence[0] = [store.initial_product]
    else:
        P_sequence[0] = [-1]

    missing_stock_intervals = []
    missing_data = []
    missing_products = []
    missing_flag = False
    overstock_intervals = []
    multiple_p_intervals = []
    conflicts_dict = collections.defaultdict(set)  # Dict with a list of conflictive_tasks, and the tasks as keys containing negative stores indexex if bounds violation, or positive if product mixes.
    # Product held by the buffer (None when empty); a new product may only enter if the level
    # was 0 at the end of the previous slot (same rule as the CP model: lambda_k => x_{k-1} = 0).
    held_product = store.initial_product if store.initial_stock else None
    unemptied_change_intervals = []
    for k in range(timespan):
        slot_products = set(P_sequence[k]) - {-1, '-1'} if 0 < k else set()
        if 0 < k and held_product is not None and sequence[k - 1] > 0 and any(p != held_product for p in slot_products):
            conflicts_dict['conflicts'] |= set(t_sequence[k])
            for task_id in t_sequence[k]:
                conflicts_dict[task_id].add(store_indx)
            if unemptied_change_intervals and unemptied_change_intervals[-1][1] == k - 1:
                unemptied_change_intervals[-1][1] = k
            else:
                unemptied_change_intervals.append([k, k])
        if 0 < k:
            sequence[k] += sequence[k - 1]
            if not len(P_sequence[k]) and sequence[k-1] and sequence[k]:
                P_sequence[k] = P_sequence[k - 1]
            elif len(P_sequence[k]) and sequence[k-1] and sequence[k]:
                P_sequence[k] += P_sequence[k] + P_sequence[k - 1]  # Merge products.
        
        if not sequence[k] and not len(P_sequence[k]): P_sequence[k] = [-1]
        
        # Remove duplicates.
        P_sequence[k] = list(set(P_sequence[k]))

        # Update the product held at the end of slot k.
        if 0 < k:
            if sequence[k] > 0:
                if len(slot_products) == 1:
                    held_product = next(iter(slot_products))
                elif held_product is None and slot_products:
                    held_product = sorted(slot_products)[0]
            else:
                held_product = None

        if sequence[k] < 0:
            conflicts_dict['conflicts'] |= set(t_sequence[k])
            for task_id in t_sequence[k]:
                conflicts_dict[task_id].add(-store_indx)
            if missing_stock_intervals and missing_stock_intervals[-1][1] == k - 1:
                missing_stock_intervals[-1][1] = k
                missing_data[-1].append(sequence[k])
                missing_products[-1].append(P_sequence[k])
            else:
                missing_stock_intervals.append([k, k])
                missing_data.append([sequence[k]])
                missing_products.append([P_sequence[k]])

        if store.max < sequence[k]:
            conflicts_dict['conflicts'] |= set(t_sequence[k])
            for task_id in t_sequence[k]:
                conflicts_dict[task_id].add(-store_indx)
            if overstock_intervals and overstock_intervals[-1][1] == k - 1:
                overstock_intervals[-1][1] = k
            else:
                overstock_intervals.append([k, k])

        if 1 < len(P_sequence[k]):
            conflicts_dict['conflicts'] |= set(t_sequence[k])
            for task_id in t_sequence[k]:
                conflicts_dict[task_id].add(store_indx)
            if multiple_p_intervals and multiple_p_intervals[-1][1] == k - 1:
                multiple_p_intervals[-1][1] = k
            else:
                multiple_p_intervals.append([k, k])

    # Print and save the intervals
    if sequence[k-1] and (store_indx not in aux.get_x_dict_values(self.P2initial_stores)):
        if verbose_flag: self.warn(f"Occupied S{store.id}/{store_indx} w/ {sequence[k-1]} u..")
    
    for i, interval in enumerate(missing_stock_intervals):
        if verbose_flag: print(Fore.BLUE + f"Missing stock in S{store.id}/{store_indx} from {interval[0]} to {interval[1]}\n-> {missing_data[i]}\n-> {t_sequence})." + Style.RESET_ALL)
        missing_flag = True

    for interval in overstock_intervals:
        if verbose_flag: print(Fore.RED + f"Overstock in S{store.id}/{store_indx} from {interval[0]} to {interval[1]}." + Style.RESET_ALL)

    for interval in multiple_p_intervals:
        if verbose_flag: print(Fore.YELLOW + f"Multiple P in S{store.id}/{store_indx} from {interval[0]} to {interval[1]}.\n{sequence}\n{P_sequence}\n{t_sequence}" + Style.RESET_ALL)

    for interval in unemptied_change_intervals:
        if verbose_flag: print(Fore.YELLOW + f"Product change without emptying S{store.id}/{store_indx} from {interval[0]} to {interval[1]}." + Style.RESET_ALL)

    if missing_flag and store_indx in aux.get_x_dict_values(self.P2initial_stores):
        self.warn(f"Missing initial stock in S{store.id}/{store_indx} ({store.initial_stock} u.).")
        print(f"P2initial_stores: {self.P2initial_stores}")

    return sequence, P_sequence, t_sequence, conflicts_dict
