import math
from src.classes.schedulerClass2_methods.Ts import rate_step
import pandas as pd
from colorama import Fore, Back, Style
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.buffer_dynamics import activity_flags

def add_tasks_constraints(self):  # Add the constraints concerning the sense of the model.
    self.reset_tasks()

    # Ensure one color per order.
    self.O2color = aux.get_colors_dict(list(self.og_orders.index))

    informed_mode = bool(self.optimizations_cnt and self.automatic_mode == 7)
    if informed_mode:
        print(Back.MAGENTA + f"Rigid speeds." + Style.RESET_ALL)
        prev_tasks = self.pop['tasks'][-1]
        # Stop at first feasible solution: the tightened model is already constrained
        # by the foundational result, so any feasible point is the warm-start target.
        # Keep the existing solver_timeout_s as a safety cap in case the tightened
        # model turns out to be infeasible (would otherwise hang forever).
        self.first_sol_flag = True
    
    # Build required tasks.
    cnt = len(self.tasks.index)-1
    for order_id, order in self.curr_orders.sort_values(by=['quantity'], ascending=[self.ascending_q_bool]).iterrows():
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
            path = path_row['path'].split(self.separator)
            lines_path = path_row['lines_path'].split(self.separator)
            stores_path = path_row['stores_path'].split(self.separator)
            
            # speeds, ds = compute_optimal_speeds(self, path_id, order_id)
            # print(Fore.BLUE + f"{path_id}: {q} =? {[speeds[i]*ds[i] for i in range(len(speeds))]}" + Style.RESET_ALL)

            for phase_indx, line_indx_str in enumerate(lines_path):
                line_indx = int(line_indx_str)
                line = self.lines.loc[line_indx]
                process = phases[phase_indx][0]
                if process != line['process']:
                    self.problem_found(f"jssp: process != self.lines.loc[line_indx]['process'] ({process} != {self.lines.loc[line_indx]['process']})")

                # Build tasks' dataframe. Line task.
                cnt += 1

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

                if informed_mode and cnt in prev_tasks.index:
                    prev_speed = int(prev_tasks.loc[cnt]['speed'])
                    speed_ub = prev_speed
                    speed = self.model.NewIntVar(0, prev_speed, f"t{cnt}_speed")
                else:
                    speed_ub = min(line['speed'], in_store.max, out_store.max if out_store_indx is not None else in_store.max)
                    speed = self.model.NewIntVar(0, speed_ub, f"t{cnt}_speed")
                quantity = self.model.NewIntVar(0, min(2*q, in_store.max, out_store.max if out_store_indx is not None else 2*q), f"t{cnt}_quantity")
                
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
                if process in [self.pick_up_process, self.remove_process]:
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
                self.total_cost    += duration * line['cost']
                self.max_total_cost += (1 if process in [self.pick_up_process, self.remove_process] else d) * line['cost']
                self.start_del_diffs += delivery - line_start_var
                self.max_freshness_sum += delivery   # paired bound for start_del_diffs (max = delivery when start=0)
                self.starts_sum += line_start_var
                # Lines and Starts auxiliaries are now created unconditionally so that
                # their values can be reported for every weight configuration; the
                # `if self.weights[...]:` guard moved to define_objective.py (only
                # folds the term into the minimised expression when active).
                self.active_tasks_sum += s_is_0.Not()
                cond_start = self.model.NewIntVar(0, self.timespan, f"t{cnt}_cond_start")
                self.model.Add(cond_start == 0).OnlyEnforceIf(s_is_0)
                self.model.Add(cond_start == line_start_var).OnlyEnforceIf(s_is_0.Not())
                self.active_starts_sum += cond_start
                self.speeds_sum += speed
                self.quantity_sum += quantity
                self.max_quantity_sum += 2 * q       # paired bound for quantity IntVar (upper bound at L78)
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
                                        'out_store':out_store_indx,
                                        'bool': s_is_0,
                                        'int': None}, index=[cnt])
                self.tasks = pd.concat([self.tasks, line_task])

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
                                    (self.tasks['phase_indx'] == phase_indx-1)]  # Previous task always will have out store ;) &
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
                        self.problem_found(f"jssp: {len(db.index)} prev tasks...!?\n{db}\n")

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
            if self.sort_orders:
                prev_start_var = 0
                for interval in self.nov[line_node]:
                    self.model.Add(prev_start_var <= interval.StartExpr())
                    self.constr_cnt += 1
                    prev_start_var = interval.StartExpr()
    else:  # By considering all possible combinations (manual NOV).
        self.problem_found(f"jssp: not alternative implemented for avoiding NO OVERLAPPING.")

    makespan_start = self.model.NewIntVar(0, self.timespan, 'makespan_s')
    self.model.AddMinEquality(makespan_start, self.tasks['start'])
    makespan_end = self.model.NewIntVar(0, self.timespan, "makespan_e")
    self.model.AddMaxEquality(makespan_end, self.tasks['end'])
    if informed_mode:
        self.makespan = self.model.NewIntVar(int(min(prev_tasks['start'])), self.timespan, 'Makespan')
    else:
        self.makespan = self.model.NewIntVar(0, self.timespan, 'Makespan')
    self.model.Add(self.makespan == makespan_end - makespan_start)
    self.model.Add(makespan_start < makespan_end)
    self.continuous_cnt += 2
    self.constr_cnt += 4

    s = 'BLOCKING' if self.blocking_tasks else 'NON-BLOCKING'
    s += '; SORTING' if self.sort_orders else ''
    s += '; BUILT-IN NOV (by intervals)' if self.built_in_nov else '; MANUAL NOV'
    s += f'; {self.n_allowed_lines} allowed lines' if self.n_allowed_lines else ''
    aux.timed_print(f"Tasks constraints added ({aux.highlight(s)}).")
