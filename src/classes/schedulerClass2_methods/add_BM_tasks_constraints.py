import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from src import auxiliar as aux

def add_BM_tasks_constraints(self):  # Add the constraints concerning the sense of the model from a benchmark.
    # Initialize all model invovled variables.
    self.reset_tasks()
    self.Ts = 1

    with open('Data\\Benchmarks\\behnke13.txt', 'r') as f:
        lines = f.readlines()
        
    first_line = [float(x) for x in lines[0].split()]
    rest_data = [[int(x) for x in line.split()] for line in lines[1:]]
    
    n_jobs = int(first_line[0])
    n_machines = int(first_line[1])
    flex = first_line[2]


    # Build lines DataFrame.
    self.og_lines = pd.DataFrame()
    for line_indx in range(n_machines):
        df = pd.DataFrame({
            'id': line_indx,
            'name': f"L{line_indx}",
            'process': f"L{line_indx}",
            'speed': self.large_limit,  # Default.
            'cost': 1,
            'in_stores': -1,
            'out_stores': -1,
            'product': None,
            'fix_cost': 0
        }, index=[line_indx])
        
        self.og_lines = pd.concat([self.og_lines, df])
    self.lines = self.og_lines.copy()

    self.og_orders = pd.DataFrame()
    cnt = -1
    for order_id in range(n_jobs):
        i = 1
        max_duration = 0
        for phase_indx in range(rest_data[order_id][0]):
            n_options = rest_data[order_id][i]
            i += 1
            curr_duration = 0
            curr_bools = []
            for task_option in range(n_options):
                line_indx = rest_data[order_id][i]-1
                duration = rest_data[order_id][i+1]
                i += 2

                if curr_duration < duration:
                    curr_duration = duration

                # Build tasks' dataframe. Line task.
                cnt += 1
                line_node = f"L{line_indx}"
                line_start_var = self.model.NewIntVar(0, self.large_limit, f"t{cnt}_start")
                line_end_var = self.model.NewIntVar(0, self.large_limit, f"t{cnt}_end")
                duration_var = self.model.NewIntVarFromDomain(cp_model.Domain.FromValues([0, duration]), f"t{cnt}_duration")
                interval = self.model.NewIntervalVar(line_start_var, duration_var, line_end_var, f"t{cnt}_interval")
                task_bool = self.model.NewBoolVar(f"t{cnt}_bool")
                curr_bools.append(task_bool)
                self.model.Add(duration_var == duration).OnlyEnforceIf(task_bool)
                self.model.Add(duration_var == 0).OnlyEnforceIf(task_bool.Not())
                # speed = self.model.NewIntVar(0, line['speed'], f"t{cnt}_s")
                # quantity = self.model.NewIntVar(0, order['quantity'], f"t{cnt}_q")
                # self.model.AddMultiplicationEquality(quantity, [duration, speed])
                self.nov[line_indx].append(interval)
                self.continuous_cnt += 3
                # self.constr_cnt += 1

                # Compute some objective terms.
                self.total_cost += duration_var*1
                # self.start_del_diffs += delivery - line_start_var

                # Define task.
                line_task = pd.DataFrame({'node': line_node,
                                        'og_line': None,
                                        'process': phase_indx,
                                        'order_id': order_id,
                                        'path_id': -1,
                                        'phase_indx': phase_indx,
                                        'start': line_start_var,
                                        'end': line_end_var,
                                        'duration': duration_var,
                                        'speed': 1,
                                        'quantity': duration_var,
                                        'in_store': -1,
                                        'out_store': -1,
                                        'bool': task_bool,
                                        'int': None}, index=[cnt])
                self.tasks = pd.concat([self.tasks, line_task])

                # Precedence constrtaints.
                if phase_indx:
                    db = self.tasks[(self.tasks['process'] == phase_indx-1) &
                                    (self.tasks['order_id'] == order_id) &
                                    (self.tasks['phase_indx'] == phase_indx-1)]
                    if 1 < len(db.index):
                        max_end = self.model.NewIntVar(0, self.large_limit, f"t{cnt}_max_end")
                        self.model.AddMaxEquality(max_end, db['end'])
                        self.model.Add(max_end <= line_start_var)
                        self.continuous_cnt += 1
                        self.constr_cnt += 2
                    elif 1 == len(db.index):
                        self.model.Add(db.iloc[0]['end'] <= line_start_var)
                        self.constr_cnt += 1
                    else:
                        self.problem_found(f"bm: no previous phase!?")
            
            # Ensure only one option for phase (controlled flexibility).
            if n_options != len(curr_bools):
                self.problem_found(f"bm: uncontrolled options!? O.O")
            self.model.AddExactlyOne(curr_bools)
            max_duration += curr_duration
        
        # Build orders DataFrame.
        df = pd.DataFrame({'product': order_id,
                            'quantity': rest_data[order_id][0],
                            'request': 0,
                            'delivery': max_duration,
                            'OGid': None}, index=[order_id])
        self.og_orders = pd.concat([self.og_orders, df])
    self.curr_orders = self.og_orders.copy()


    if self.built_in_nov:  # By the intervals built-in method.
        for node in self.nov.keys():
            self.model.AddNoOverlap(self.nov[node])
            self.constr_cnt += 1
    else:  # By considering all possible combinations (manual NOV).
        self.problem_found(f"rest_data: not alternative implement for no overlapping.")

    makespan_start = self.model.NewIntVar(0, self.large_limit, 'makespan_s')
    self.model.AddMinEquality(makespan_start, self.tasks['start'])
    makespan_end = self.model.NewIntVar(0, self.large_limit, "makespan_e")
    self.model.AddMaxEquality(makespan_end, self.tasks['end'])
    self.makespan = makespan_end - makespan_start
    self.continuous_cnt += 2
    self.constr_cnt += 2

    s = 'BLOCKING' if self.blocking_tasks else 'NON-BLOCKING'
    s += '; SORTING' if self.sort_orders else ''
    s += '; BUILT-IN NOV (by intervals)' if self.built_in_nov else '; MANUAL NOV'
    s += f'; {self.n_allowed_lines} allowed lines' if self.n_allowed_lines else ''
    aux.timed_print(f"Tasks constraints added ({aux.highlight(s)}).")
