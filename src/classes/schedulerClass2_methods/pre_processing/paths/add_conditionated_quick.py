import collections
import time
import pandas as pd

from src import auxiliar as aux
from colorama import init, Fore, Back, Style

from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.pre_processing.paths.cpf import check_path_feasibility
from src.classes.schedulerClass2_methods.cp.add_remove_task import add_remove_task

def add_conditionated_quick(self, prev_tasks, conflictive_tasks):  # Add the constraints concerning the buffers' management given a tasks schedule.
    # Keep the working horizon >= the held warm-start so reset_tasks sizes its timespan-bound
    # arrays (buff_sequence, t2bools) large enough for the held tasks; otherwise a held task past
    # the old horizon would index those arrays out of range during placement/simulation.
    if len(prev_tasks.index):
        _held = prev_tasks[0 < prev_tasks['quantity']]
        if len(_held.index) and self.timespan < int(_held['end'].max()):
            aux.timed_print(f"Extending horizon {self.timespan}->{int(_held['end'].max())} to hold the chained warm-start.")
            self.timespan = int(_held['end'].max())
    self.reset_tasks()
    cnt = -1
    min_k = 0
    predefined_tasks = []
    already_dropped_orders = set()
    new_conflictive_tasks = set(conflictive_tasks)
    self.nov2 = collections.defaultdict(list)
    # print(f"BEFORE CONDITIONATED:\n{prev_tasks[0 < prev_tasks['quantity']]}")
    # print(self.curr_orders)
    if len(conflictive_tasks) and self.automatic_mode == 5:
        self.problem_found(f"cond: automatic_mode==5 (chained CP) with conflictive tasks!?")
    elif len(conflictive_tasks):
        self.tasks = prev_tasks.copy()
        min_k = self.timespan
        # Conflict ids come from the last solution; residue-removal tasks are rebuilt with new ids
        # when the schedule is re-expressed on another Ts, so only ids still present are used.
        for task_id, task in prev_tasks.loc[[t for t in conflictive_tasks if t in prev_tasks.index]].iterrows():
            order_id = task['order_id']
            if order_id not in already_dropped_orders:
                db = prev_tasks[(prev_tasks['order_id'] == task['order_id'])]
                self.tasks = self.tasks.drop(db.index)
                min_k = min(list(db['start']) + [min_k])
                already_dropped_orders.add(order_id)
                new_conflictive_tasks |= set(db.index)
        predefined_tasks = list(self.tasks.index)
        print(f"Min k={min_k} ; conflicts={len(conflictive_tasks)}->{len(new_conflictive_tasks)} ({len(already_dropped_orders)}/{len(self.curr_orders.index)}) -> holded={len(predefined_tasks)}=?{len(self.tasks.index)}/{len(prev_tasks.index)}")
        # Populate store in_tasks/out_tasks for predefined tasks so simulate_store accounts for them.
        for task_id_p, task_p in self.tasks.iterrows():
            in_store_p = self.stores[int(task_p['in_store'])]
            in_store_p.out_tasks.append(task_id_p)
            if task_p['process'] not in [self.pick_up_process, self.remove_process]:
                out_store_p = self.stores[int(task_p['out_store'])]
                out_store_p.in_tasks.append(task_id_p)
            self.nov2[task_p['node']].append((task_p['start'], task_p['end']))
    elif len(prev_tasks):
        for task_id, line_task in prev_tasks.iterrows():                
            cnt += 1
            line_node = line_task['node']
            
            # # Add line bool dependence.
            line_indx = int(line_node.split('L')[1])
            # if line_indx not in self.L2bools.keys():
            #     self.L2bools[line_indx] = self.model.NewBoolVar(f"L{line_indx}_bool")
            #     self.boolean_cnt += 1
            # if not line_task['bool']:
            #     self.model.Add(self.L2bools[line_indx] == 1)

            # Add interval for no overlapping.
            interval = self.model.NewIntervalVar(line_task['start'], line_task['duration'], line_task['end'], f"t{cnt}_interval")
            self.nov[line_node].append(interval)
            self.nov2[line_node].append((line_task['start'], line_task['end']))

            # Compute some objective terms.
            line = self.lines.loc[line_indx]
            self.total_cost += line_task['duration']*line['cost']

            # Add I/O tasks to stores.
            in_store_indx = line_task['in_store']
            in_store = self.stores[in_store_indx]
            in_store.out_tasks.append(cnt)
            if line_task['process'] not in [self.pick_up_process, self.remove_process]:
                out_store_indx = line_task['out_store']
                out_store = self.stores[out_store_indx]
                out_store.in_tasks.append(cnt)
            else:
                out_store_indx = None

            for k in range(self.timespan+1):
                task_k_bool = 1 if line_task['start'] < k <= line_task['end'] else 0
                self.t2bools[cnt].append(task_k_bool)
            
            if sum(self.t2bools[cnt]) != line_task['duration']:
                self.warn(f"cond quick: wrong checking with t{cnt}\n{line_task}.")

            self.tasks = pd.concat([self.tasks, prev_tasks.loc[task_id].to_frame().T], ignore_index=True)
        predefined_tasks = list(self.tasks.index)
        if len(predefined_tasks): print(f"Min k={min_k} -> holded={len(predefined_tasks)}=?{len(self.tasks.index)}/{len(prev_tasks.index)}")

    # Recompute buff_sequence for all stores that carry predefined tasks, so that
    # cpf.py's retry while-loop (which reads out_store.buff_sequence directly) sees
    # the real occupied time windows and doesn't place new tasks into already-used slots.
    if len(self.tasks.index):
        for store_indx_r, store_r in enumerate(self.stores):
            if len(store_r.in_tasks) or len(store_r.out_tasks):
                seq_r, P_seq_r, _, _ = simulate_store(self, store_indx_r, store_r, self.tasks, False)
                store_r.buff_sequence = seq_r
                store_r.P_sequence = P_seq_r

    # Build new required tasks.
    nov_fb = check_overlapping(self.nov2)
    new_tasks_ids = []
    if len(nov_fb.keys()): 
        print(aux.highlight(nov_fb))
    
    start = time.time()

    # Iterate over paths for each order to schedule it.
    paths_cnt = 0
    predefined_order_ids = set(self.tasks.loc[predefined_tasks]['order_id'].unique()) if predefined_tasks else set()

    # Orders to (re)schedule: the current group PLUS any previously-allocated orders that the
    # conflict branch dropped above. Re-queuing the dropped orders guarantees a repaired order
    # is re-placed instead of silently vanishing (which shrinks # total orders across iterations).
    orders_to_schedule = self.curr_orders
    if already_dropped_orders:
        redo_ids = [oid for oid in already_dropped_orders
                    if oid in self.og_orders.index and oid not in self.curr_orders.index]
        if redo_ids:
            orders_to_schedule = pd.concat([self.curr_orders, self.og_orders.loc[redo_ids]])
            print(aux.highlight(f"Re-queuing {len(redo_ids)} dropped order(s) for rescheduling: {redo_ids}"))

    for order_id, order in orders_to_schedule.sort_values(by=['quantity', 'product'], ascending=[self.ascending_q_bool, True]).iterrows():
        if order_id in predefined_order_ids:
            self.problem_found(f"Order O{order_id} is already scheduled from previous solve")
            continue  # Already scheduled from previous solve; stores are already updated.
        print(f"{Fore.MAGENTA}O{order_id}:{Style.RESET_ALL}")
        product = order['product']
        q = order['quantity']
        delivery = order['delivery']

        # Select succeeding nodes.
        min_end = self.large_limit
        min_path_id = None
        min_speeds = []
        min_ds = []
        min_starts = []
        i2excludedS = collections.defaultdict(set)  # To avoid checking of the same stores (same conflict).
        ## Evaluem tots els paths possibles per l'ordre i guardem el més ràpid.
        for path_id in self.O2P_sol[order_id]:
            path_row = self.paths.loc[path_id]
            path = path_row['path'].split(self.separator)
            
            if not sum([(1 if i < len(path) and 'S' in path[i] and int(path[i].split('S')[1]) in i2excludedS[i] else 0) for i in i2excludedS.keys()]):
                feasible, line_end, path_id, speeds, ds, i2excludedS, starts = check_path_feasibility(self, order, order_id, path_id, i2excludedS, self.tasks.copy())

                paths_cnt += 1
                if feasible and line_end < min_end:
                    min_end = line_end
                    min_path_id = path_id
                    min_speeds = speeds
                    min_ds = ds
                    min_starts = starts
                    print(Fore.CYAN + f"{min_path_id}: Mk={min_end}" + Style.RESET_ALL)
                    # break
                elif feasible:
                    # print(f"Mk: {prev_end} ; {path_id}: {self.paths.loc[path_id]['path']}")
                    print('.', end='')

        # Save best choice.
        if min_path_id is not None:
            line_i = -1
            path_row = self.paths.loc[min_path_id]
            path = path_row['path'].split(self.separator)
            for path_i, node in enumerate(path):
                if 'L' in node:
                    line_i += 1
                    speed = min_speeds[line_i]
                    d = min_ds[line_i]
                    line_indx = int(node.split('L')[1])
                    line = self.og_lines.loc[line_indx]
                    task_id = (max(self.tasks.index) + 1) if len(self.tasks.index) else 0

                    # Precedence dependence.
                    line_start = min_starts[line_i]
                    line_end = line_start + d

                    # In store.
                    in_store_indx = int(path[path_i-1].split('S')[1])
                    in_store = self.stores[in_store_indx]
                    
                    # Out store.
                    if path_i+2 < len(path):
                        out_store_indx = int(path[path_i+1].split('S')[1])
                        out_store = self.stores[out_store_indx]
                    else:
                        out_store_indx = None

                    # print(Fore.GREEN + f"{self.stores[in_store_indx].buff_sequence}" + Style.RESET_ALL)
                    # if i+2 < len(path): print(Fore.RED + f"{self.stores[out_store_indx].buff_sequence}" + Style.RESET_ALL)
                    # print()
                    
                    # Compute some objective terms.
                    self.total_cost += d*line['cost']
                    self.start_del_diffs += delivery - line_start
                    self.starts_sum += line_start
                    self.speeds_sum += speed
                    self.max_starts_sum += delivery
                    self.max_speeds_sum += line['speed']

                    # Add I/O tasks to stores.
                    in_store.out_tasks.append(task_id)
                    if out_store_indx is not None:
                        out_store.in_tasks.append(task_id)

                    # Build tasks' dataframe.
                    line_task = pd.DataFrame({'node': node,
                                            'og_line': None,
                                            'process': line['process'],
                                            'order_id': order_id,
                                            'product': product,
                                            'path_id': min_path_id,
                                            'phase_indx': line_i,
                                            'start': line_start,
                                            'end': line_end,
                                            'duration': d,
                                            'speed': speed,
                                            'quantity': int(d*speed),
                                            'in_store': in_store_indx,
                                            'out_store': out_store_indx,
                                            'bool': None,
                                            'int': None}, index=[task_id])
                    self.tasks = pd.concat([self.tasks, line_task])

                    # Update store sequence from current tasks.
                    sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, in_store_indx, in_store, self.tasks)
                    in_store.buff_sequence = sequence
                    in_store.P_sequence = P_sequence
                    out_conflictive_tasks = []
                    out_conflicts_dict = collections.defaultdict(set)
                    if out_store_indx is not None:
                        out_sequence, out_P_sequence, out_t_sequence, out_conflicts_dict = simulate_store(self, out_store_indx, out_store, self.tasks)
                        out_store.buff_sequence = out_sequence
                        out_store.P_sequence = out_P_sequence

                    if len(conflicts_dict['conflicts']) + len(out_conflicts_dict['conflicts']):
                        self.problem_found(f"quick: {len(conflicts_dict['conflicts'])} conflictive tasks in S{in_store_indx} and {len(out_conflicts_dict['conflicts'])} in S{out_store_indx} for O{order_id} with path {min_path_id}: {self.paths.loc[min_path_id]['path']}")

                    # Check if previous task dealt with greater quantity.# Check diff with the previous task.
                    # Removal is gated by removing_flag; by default only update_Ts drains residues.
                    if self.removing_flag and line_i and speed*d < min_speeds[line_i-1]*min_ds[line_i-1]:
                        diff = min_speeds[line_i-1]*min_ds[line_i-1] - speed*d
                        if diff:
                            task_id = (max(self.tasks.index) + 1) if len(self.tasks.index) else 0
                            self.tasks, line_start, line_end = add_remove_task(self, self.tasks, task_id, in_store_indx, diff, line_end,
                                                                               order_id, product, min_path_id, line_i, d=1, overflow='allow')
                            print(Fore.RED + Back.CYAN + f"Removing {diff}=?{in_store.buff_sequence[line_end]-in_store.initial_stock} from S{in_store_indx} at k={line_start}" + Style.RESET_ALL)
                            
                            # Update store sequence from current tasks.
                            sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, in_store_indx, in_store, self.tasks)
                            in_store.buff_sequence = sequence
                            in_store.P_sequence = P_sequence
                            if len(conflicts_dict['conflicts']) + len(out_conflicts_dict['conflicts']):
                                self.problem_found(f"quick !!!!: {len(conflicts_dict['conflicts'])} conflictive tasks in S{in_store_indx} with path {min_path_id}: {self.paths.loc[min_path_id]['path']}")
                                
                            print(Fore.RED + Back.BLUE + f"Removed {diff}? -> {in_store.buff_sequence[line_end]-in_store.initial_stock} from S{in_store_indx} at k={line_start}" + Style.RESET_ALL)
            print(Fore.BLACK + Back.GREEN + f"Min end={min_end} ; {min_path_id}: {self.paths.loc[min_path_id]['path']}" + Style.RESET_ALL)
        else:
            print(Fore.BLACK + Back.RED + f"It was not possible..." + Style.RESET_ALL)
            # A previously-allocated order that we dropped for conflict repair and could NOT
            # re-place is a real loss of an already-committed order — surface it loudly instead
            # of letting # total orders silently shrink.
            if order_id in already_dropped_orders:
                self.warn(f"HIH: re-queued order O{order_id} (dropped for conflict repair) could not be re-scheduled within the timespan — it is being lost.")

    # SAVE MODEL.
    # Escrivim els resultats en format Solver, per tal que el IncreasePop ho entengui.
    if len(self.tasks.index):
        makespan_start = min(self.tasks['start'])
        makespan_end = max(self.tasks['end'])
        self.makespan = makespan_end - makespan_start

        if self.timespan < makespan_end:
            self.warn(f"QUICK is returning a solution longer than the latest delivery date ({self.timespan} < {self.makespan}).")

        aux.timed_print(f"makespan={aux.highlight(self.makespan)} / {self.timespan} <- {min(self.makespan*3, self.total_slowest_mk)}; iterated_paths={paths_cnt}/{len(self.paths.index)} ; scheduled_orders={len((set(self.tasks['order_id'].unique()) & set(self.curr_orders.index)))}/{len(self.curr_orders.index)}") 
        # self.timespan = min(self.makespan, self.total_slowest_mk)
        if len(self.tasks['order_id'].unique()) < len(self.curr_orders.index):
            self.warn('QUICK fails when ordered quantities are greater than the stores. May it be the case?')

        self.terms[0] = self.makespan
        self.terms[1] = self.total_cost
        self.terms[2] = self.start_del_diffs

        from src.classes.schedulerClass2_methods.cp.buffer_dynamics import weighted_objective
        self.full_objective = weighted_objective(self)

        self.last_sols_num = 1
        self.increase_pop(f"QUICK" if not self.repeat_opt_HIH else f"HIH", [], f" FEAS {len(self.tasks['order_id'].unique())}/{len(self.curr_orders.index)}", 0, time.time() - start)
    else:
        self.increase_pop(f"QUICK" if not self.repeat_opt_HIH else f"HIH", [], self.no_sol_str, 0, time.time() - start)
    
    if self.repeat_opt_HIH: self.repeat_opt_HIH = False  # After saving it as solver="HIH", which is the identifier to save their task for next iterations.