import math
from src.classes.schedulerClass2_methods.Ts import rate_step
import pandas as pd
from colorama import Fore, Style
import collections
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.buffer_dynamics import activity_flags, add_buffer_dynamics
from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping
from src.classes.schedulerClass2_methods.pre_processing.paths.compute_optimal_speeds import compute_optimal_speeds
from ortools.sat.python import cp_model

def add_conditionated_constraints(self, prev_tasks, conflictive_tasks):  # Add the constraints concerning the buffers' management given a tasks schedule.
    # Keep the working horizon >= the held warm-start so reset_tasks sizes its timespan-bound
    # arrays (buff_sequence, t2bools) and the CP var domains (NewIntVar(0, timespan)) large enough
    # for the held tasks. Held tasks past the old horizon would otherwise be unrepresentable.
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
    new_conflictive_tasks = set()  # Conflicts are repaired by fix_schedule_quick, never here.
    self.nov2 = collections.defaultdict(list)
    # print(f"BEFORE CONDITIONATED:\n{prev_tasks[0 < prev_tasks['quantity']]}")
    # print(self.curr_orders)
    # Conflict repair is delegated to fix_schedule_quick; it must never be handled here.
    # if len(conflictive_tasks) and self.automatic_mode == 5:
    #     self.problem_found(f"cond: automatic_mode==5 (chained CP) with conflictive tasks!?")
    # elif len(conflictive_tasks):
    #     self.tasks = prev_tasks.copy()
    #     min_k = self.timespan
    #     for task_id, task in prev_tasks.loc[list(conflictive_tasks)].iterrows():
    #         order_id = task['order_id']
    #         if order_id not in already_dropped_orders:
    #             db = prev_tasks[(prev_tasks['order_id'] == task['order_id'])]
    #             self.tasks = self.tasks.drop(db.index)
    #             min_k = min(list(db['start']) + [min_k])
    #             already_dropped_orders.add(order_id)
    #             new_conflictive_tasks |= set(db.index)
    #     self.tasks = pd.DataFrame()
    #     print(f"Min k={min_k} ; conflicts={len(conflictive_tasks)}->{len(new_conflictive_tasks)} ({len(already_dropped_orders)}/{len(self.curr_orders.index)}) -> holded={len(predefined_tasks)}=?{len(self.tasks.index)}/{len(prev_tasks.index)}")
    if len(prev_tasks):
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
            self.total_cost     += line_task['duration'] * line['cost']
            self.max_total_cost += int(line_task['duration']) * line['cost']
            # Held tasks are fixed, so their freshness / speed / quantity contributions are
            # constants; add them (and their paired bounds) so define_objective normalizes
            # terms[2] (freshness) and terms[5] (quantity) over held + new tasks alike.
            order_h = self.og_orders.loc[line_task['order_id']]
            self.start_del_diffs   += int(order_h['delivery']) - int(line_task['start'])
            self.max_freshness_sum += int(order_h['delivery'])
            # Held tasks are active: count them in Tasks and Starts and in the Starts bound too,
            # so every term and bound covers held + new tasks (S^max = D^max = sum of t^d over all slots).
            self.active_tasks_sum  += 1
            self.active_starts_sum += int(line_task['start'])
            self.max_starts_sum    += int(order_h['delivery'])
            self.speeds_sum        += int(line_task['speed'])
            self.max_speeds_sum    += line['speed']
            self.quantity_sum      += int(line_task['quantity'])
            self.max_quantity_sum  += 2 * int(order_h['quantity'])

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
            
            if sum(self.t2bools[cnt]) != line_task['duration'] and line_task['end'] < self.timespan:
                self.problem_found(f"cond: wrong checking with t{cnt}\n{line_task}.")

            self.tasks = pd.concat([self.tasks, prev_tasks.loc[task_id].to_frame().T], ignore_index=True)
        predefined_tasks = list(self.tasks.index)
        if len(predefined_tasks): print(f"Min k={min_k} -> holded={len(predefined_tasks)}=?{len(self.tasks.index)}/{len(prev_tasks.index)}")

    predefined_order_ids = set(self.tasks.loc[predefined_tasks]['order_id'].unique()) if predefined_tasks else set()

    # Build new required tasks.
    nov_fb = check_overlapping(self.nov2)
    new_tasks_ids = []
    if len(nov_fb.keys()):
        print(aux.highlight(nov_fb))
        self.problem_found(f"cond: overlapping prev_tasks detected before CP solve: {nov_fb}")
        return
    for order_id, order in self.curr_orders.sort_values(by=['quantity'], ascending=[self.ascending_q_bool]).iterrows():
        if order_id in predefined_order_ids:
            continue  # Already fixed from prev_tasks; don't create duplicate variable intervals.
        product = order['product']
        formula = self.formulas[product]
        phases = aux.get_phases(formula)
        q = order['quantity']
        request = order['request']
        delivery = order['delivery']
        buffer_time_start = request # int(self.O2S_sol[order_id][1]*self.time_in_buffer/self.Ts) if self.kbfba_flag else request
        buffer_time_end = delivery # int((self.O2S_sol[order_id][1]+1)*self.time_in_buffer/self.Ts) if self.kbfba_flag else delivery
        
        for path_id in self.O2P_sol[order_id]:
            path_row = self.paths.loc[path_id]
            lines_path = path_row['lines_path'].split(self.separator)
            stores_path = path_row['stores_path'].split(self.separator)
            
            # speeds, ds = compute_optimal_speeds(self, path_id, order_id)
            # print(Fore.BLUE + f"{path_id}: {q} =? {[speeds[i]*ds[i] for i in range(len(speeds))]}" + Style.RESET_ALL)

            for phase_indx, line_indx_str in enumerate(lines_path):
                line_indx = int(line_indx_str)
                line = self.lines.loc[line_indx]
                process = phases[phase_indx][0]
                if process != line['process']:
                    self.problem_found(f"cond: process != self.lines.loc[line_indx]['process'] ({process} != {self.lines.loc[line_indx]['process']})")

                # Build tasks' dataframe. Line task.
                cnt += 1
                if cnt in new_conflictive_tasks or not len(new_conflictive_tasks):
                    # Add I/O tasks to stores.
                    in_store_indx = int(stores_path[phase_indx])
                    in_store = self.stores[in_store_indx]
                    in_store.out_tasks.append(cnt)
                    if process not in [self.pick_up_process, self.remove_process]:
                        out_store_indx = int(stores_path[phase_indx+1])
                        out_store = self.stores[out_store_indx]
                        out_store.in_tasks.append(cnt)
                    else:
                        out_store_indx = None
                    
                    # Initialize main variables.
                    line_node = f"L{line_indx}"
                    line_start_var = self.model.NewIntVar((request if process not in [self.pick_up_process, self.remove_process] else buffer_time_start), 
                                                        (delivery if process not in [self.pick_up_process, self.remove_process] else buffer_time_end)-self.eps_h(), f"t{cnt}_start")
                    line_end_var = self.model.NewIntVar((request if process not in [self.pick_up_process, self.remove_process] else buffer_time_start), 
                                                        (delivery if process not in [self.pick_up_process, self.remove_process] else buffer_time_end)-self.eps_h(), f"t{cnt}_end")
                    d = min(2*math.ceil(q/line['speed']), delivery-request) if self.informed_duration_flag else delivery-request
                    duration = self.model.NewIntVar(0, d if process not in [self.pick_up_process, self.remove_process] else 1, f"t{cnt}_duration")
                    speed_ub = min(line['speed'], in_store.max, out_store.max if out_store_indx is not None else in_store.max)
                    speed = self.model.NewIntVar(0, speed_ub, f"t{cnt}_speed")
                    quantity = self.model.NewIntVar(0, 2*order['quantity'], f"t{cnt}_quantity")

                    k_rate = rate_step(self)
                    if 1 < k_rate:  # rate grid (ts_rate_grid_flag): speed = k_rate * m
                        m_rate = self.model.NewIntVar(0, int(speed_ub) // k_rate, f"t{cnt}_speed_m")
                        self.model.Add(speed == k_rate * m_rate)
                    self.model.AddMultiplicationEquality(quantity, [duration, speed])

                    # Next lines stand for AddDivisionEquality (d=q/speed).
                    s_is_0 = self.model.NewBoolVar(f"t{cnt}_is_0")
                    self.model.Add(speed == 0).OnlyEnforceIf(s_is_0)
                    self.model.Add(0 < speed).OnlyEnforceIf(s_is_0.Not())
                    self.model.Add(duration == 0).OnlyEnforceIf(s_is_0)
                    if process in [self.pick_up_process , self.remove_process]:
                        self.model.Add(duration == 1).OnlyEnforceIf(s_is_0.Not())
                    else:
                        self.model.Add(0 < duration).OnlyEnforceIf(s_is_0.Not())
                    self.model.Add(quantity == 0).OnlyEnforceIf(s_is_0)
                    self.model.Add(0 < quantity).OnlyEnforceIf(s_is_0.Not())

                    # if line_indx not in self.L2bools.keys():
                    #     self.L2bools[line_indx] = self.model.NewBoolVar(f"L{line_indx}_bool")
                    #     self.boolean_cnt += 1
                    # self.model.AddImplication(s_is_0.Not(), self.L2bools[line_indx])
                    
                    interval = self.model.NewIntervalVar(line_start_var, duration, line_end_var, f"t{cnt}_interval")
                    self.nov[line_node].append(interval)
                    self.continuous_cnt += 5
                    self.boolean_cnt += 1
                    self.constr_cnt += 7

                    # Compute some objective terms.
                    self.total_cost     += duration * line['cost']
                    self.max_total_cost += (1 if process in [self.pick_up_process, self.remove_process] else d) * line['cost']
                    self.start_del_diffs += delivery - line_start_var
                    self.max_freshness_sum += delivery   # paired bound for start_del_diffs
                    self.starts_sum += line_start_var
                    # Lines / Starts auxiliaries now built unconditionally — the
                    # weight check moved to define_objective.py.
                    self.active_tasks_sum += s_is_0.Not()
                    cond_start = self.model.NewIntVar(0, self.timespan, f"t{cnt}_cond_start")
                    self.model.Add(cond_start == 0).OnlyEnforceIf(s_is_0)
                    self.model.Add(cond_start == line_start_var).OnlyEnforceIf(s_is_0.Not())
                    self.active_starts_sum += cond_start
                    self.speeds_sum += speed
                    self.quantity_sum += quantity
                    self.max_quantity_sum += 2 * q       # paired bound for quantity IntVar
                    self.max_starts_sum += delivery
                    self.max_speeds_sum += line['speed']

                    # Define task.
                    line_task = pd.DataFrame({'node': line_node,
                                            'og_line': None,
                                            'process': process,
                                            'order_id': order_id,
                                            'product': product,
                                            'path_id': path_id,
                                            'phase_indx': phase_indx,
                                            'start': line_start_var,
                                            'end': line_end_var,
                                            'duration': duration,
                                            'speed': speed,
                                            'quantity': quantity,
                                            'in_store': in_store_indx,
                                            'out_store': out_store_indx,
                                            'bool': s_is_0,
                                            'int': None}, index=[cnt])
                    self.tasks = pd.concat([self.tasks, line_task])
                    new_tasks_ids.append(cnt)

                    if self.modelling_case:
                        # Activity flags only inside the feasible window: start >= request, end <= delivery - horizon_slack.
                        self.t2bools[cnt] = activity_flags(self, cnt, line_start_var, line_end_var, duration,
                                                           int(request) + 1, min(int(delivery) - self.eps_h(), self.timespan))

                    # Precedence constrtaints.
                    if phase_indx:
                        prev_line_indx = int(lines_path[phase_indx-1])
                        prev_line = self.lines.loc[prev_line_indx]
                        db = self.tasks[(self.tasks['node'] == f"L{prev_line_indx}") &
                                        (self.tasks['process'] == prev_line['process']) &
                                        (self.tasks['order_id'] == order_id) &
                                        (self.tasks['path_id'] == path_id) &
                                        (self.tasks['phase_indx'] == phase_indx-1)]
                                        # (self.tasks['in_store'] == int(stores_path[phase_indx-1])) &
                                        # (self.tasks['out_store'] == int(stores_path[phase_indx]))]  # Previous task always will have out store ;)
                        if len(db.index) == 1:
                            prev_task_id = db.index[0]
                            prev_task = self.tasks.loc[prev_task_id]
                            if self.blocking_tasks:
                                self.model.Add(prev_task['end'] <= line_start_var)
                            else:
                                s1_s0 = self.model.NewBoolVar(f"t{cnt}_s1_<_t{prev_task_id}_s0")
                                self.model.Add(speed < prev_task['speed']).OnlyEnforceIf(s1_s0)
                                self.model.Add(prev_task['speed'] <= speed).OnlyEnforceIf(s1_s0.Not())

                                self.model.Add(prev_task['start']+1 <= line_start_var).OnlyEnforceIf(s1_s0)  # Pot començar just després de l'anterior.
                                self.model.Add(prev_task['end']+1 <= line_end_var).OnlyEnforceIf(s1_s0.Not())  # Si acaba just després de l'anterior sempre cumplirà.
                                self.boolean_cnt += 1
                                self.constr_cnt += 3
                            self.model.Add(quantity <= prev_task['quantity'])  # To ensure flow continuity.
                            self.constr_cnt += 2
                        else:
                            self.problem_found(f"cond: {len(db.index)} prev tasks...!?\n{db}\n")
                # else:  # Holded tasks  -- REMOVED (positional held-by-cnt branch).
                #   prev_tasks.loc[cnt] assumed cnt == prev_tasks label, which breaks after a
                #   forced HIH (one path per order) or once quantity==0 tasks are filtered out.
                #   All previous tasks are now held up-front by the `if len(prev_tasks)` loop
                #   above; only genuinely new orders reach this point and are built fresh.
                #     line_task = prev_tasks.loc[cnt]
                #     line_node = line_task['node']
                #
                #     # Add interval for no overlapping.
                #     interval = self.model.NewIntervalVar(line_task['start'], line_task['duration'], line_task['end'], f"t{cnt}_interval")
                #     self.nov[line_node].append(interval)
                #
                #     # Compute some objective terms.
                #     line = self.lines.loc[line_indx]
                #     self.total_cost     += line_task['duration'] * line['cost']
                #     self.max_total_cost += int(line_task['duration']) * line['cost']
                #     self.start_del_diffs += delivery - line_task['start']
                #
                #     # Add I/O tasks to stores.
                #     in_store_indx = line_task['in_store']
                #     in_store = self.stores[in_store_indx]
                #     in_store.out_tasks.append(cnt)
                #     if line_task['process'] not in [self.pick_up_process, self.remove_process]:
                #         out_store_indx = line_task['out_store']
                #         out_store = self.stores[out_store_indx]
                #         out_store.in_tasks.append(cnt)
                #     else:
                #         out_store_indx = None
                #
                #     if self.modelling_case:
                #         for k in range(self.timespan+1):
                #             task_k_bool = 1 if line_task['start'] < k <= line_task['end'] else 0
                #             self.t2bools[cnt].append(task_k_bool)
                #
                #         if sum(self.t2bools[cnt]) != line_task['duration']:
                #             self.problem_found(f"cond: wrong checking 2 with t{cnt}.")
                #
                #     self.tasks = pd.concat([self.tasks, prev_tasks.loc[[cnt]]])

        for phase_indx, phase in enumerate(phases):
            self.model.Add(q <= self.tasks[(self.tasks['order_id'] == order_id) & (self.tasks['phase_indx'] == phase_indx)]['quantity'].sum())
            self.constr_cnt += 1
            if self.n_allowed_lines:
                step_tasks = self.tasks[(self.tasks['order_id'] == order_id) & (self.tasks['phase_indx'] == phase_indx)]
                self.model.Add(len(step_tasks.index)-self.n_allowed_lines == step_tasks['bool'].sum())  # Only one task per step and order.
                self.constr_cnt += 1

    if self.built_in_nov:  # By the intervals built-in method.
        for line_node in self.nov.keys():
            self.model.AddNoOverlap(self.nov[line_node])
            self.constr_cnt += 1
    else:  # By considering all possible combinations (manual NOV).
        self.problem_found(f"cond: not alternative implement for no overlapping.")

    makespan_start = self.model.NewIntVar(0, self.timespan, 'makespan_s')
    # self.model.AddMinEquality(makespan_start, list(self.tasks.loc[new_tasks_ids]['start']))
    self.model.AddMinEquality(makespan_start, list(self.tasks['start']))
    makespan_end = self.model.NewIntVar(0, self.timespan, "makespan_e")
    # self.model.AddMaxEquality(makespan_end, list(self.tasks.loc[new_tasks_ids]['end']))
    self.model.AddMaxEquality(makespan_end, list(self.tasks['end']))
    self.makespan = makespan_end - makespan_start
    self.continuous_cnt += 2
    self.constr_cnt += 2

    if self.combined_makespan_obj:
        makespan_start2 = self.model.NewIntVar(0, self.timespan, 'makespan_s')
        self.model.AddMinEquality(makespan_start2, list(self.tasks['start']))
        makespan_end2 = self.model.NewIntVar(0, self.timespan, "makespan_e")
        self.model.AddMaxEquality(makespan_end2, list(self.tasks['end']))
        self.makespan = (makespan_end - makespan_start) + 10*(makespan_end2 - makespan_start2)
        self.continuous_cnt += 2
        self.constr_cnt += 2

    s = 'BLOCKING' if self.blocking_tasks else 'NON-BLOCKING'
    s += '; SORTING' if self.sort_orders else ''
    s += '; BUILT-IN NOV (by intervals)' if self.built_in_nov else '; MANUAL NOV'
    s += f'; {self.n_allowed_lines} allowed lines' if self.n_allowed_lines else ''
    aux.timed_print(f"Tasks constraints added ({aux.highlight(s)}).")


    # Buffer layer (shared with Method 2): committed tasks contribute constants, new tasks variables.
    add_buffer_dynamics(self)

    if len(self.problems): return  # Firewall
