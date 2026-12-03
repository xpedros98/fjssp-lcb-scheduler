import copy
import numpy as np
import pandas as pd
from colorama import Fore, Back, Style
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.validate.first_available_line_start import first_available_line_start
from src.classes.schedulerClass2_methods.pre_processing.paths.compute_optimal_speeds import compute_optimal_speeds
from src import auxiliar as aux

def check_path_feasibility(self, order, order_id, path_id, i2excludedS, sim_tasks):
    product = order['product']
    q = order['quantity']
    request = order['request']
    delivery = order['delivery']

    path_row = self.paths.loc[path_id]
    path = path_row['path'].split(self.separator)
    # print(path)

    # Compute optimal speeds.
    speeds, ds = compute_optimal_speeds(self, path_id, order_id)
    # print(Fore.BLUE + f"{path_id}: {q} =? {[speeds[i]*ds[i] for i in range(len(speeds))]}" + Style.RESET_ALL)
    


    # print(f"{path_id}: {self.paths.loc[path_id]['path']}")
    sim_stores = copy.deepcopy(self.stores)
    feasible = True
    line_i = -1
    starts = []
    for path_i, node in enumerate(path):
        if 'L' in node:
            line_i += 1
            speed = speeds[line_i]
            d = ds[line_i]
            line_indx = int(node.split('L')[1])
            line = self.og_lines.loc[line_indx]
            task_id = (max(sim_tasks.index) + 1) if len(sim_tasks.index) else 0

            # Precedence dependence.
            line_start = request
            if line_i:
                if speed < speeds[line_i-1]:
                    line_start = max(request, starts[-1]+1)
                else:
                    line_start = max(request, starts[-1]+ds[line_i-1]+1-d)
            
            # Try to shift the task earlier.
            intervals = []
            if len(sim_tasks.index) and len(sim_tasks[sim_tasks['node'] == node].index):            
                for task_id2, task in sim_tasks[sim_tasks['node'] == node].sort_values(by=['start'], ascending=[True]).iterrows():
                    if task['start'] < task['end']: intervals.append((task['start'], task['end']))

                if len(intervals):
                    prev_line_start = line_start
                    line_start = first_available_line_start(self, line_start, intervals, d)
                    if prev_line_start != line_start:
                        # print(Fore.LIGHTBLUE_EX + f"{path_id}: L{line_indx} shifted {prev_line_start}->{line_start}" + Style.RESET_ALL)
                        pass

            line_end = line_start + d

            # In store.
            in_store_indx = int(path[path_i-1].split('S')[1])
            in_store = copy.deepcopy(sim_stores[in_store_indx])
            if in_store.max < q:
                i2excludedS[path_i].add(in_store_indx)
                print(Fore.BLACK + Back.YELLOW + f"S{in_store_indx} in max not enough {in_store.max}<?{q} ({self.P2S_bounds[product]})" + Style.RESET_ALL)
                feasible = False
                break
            
            # Out store.
            out_store_indx = None
            if path_i+2 < len(path):
                out_store_indx = int(path[path_i+1].split('S')[1])
                out_store = copy.deepcopy(sim_stores[out_store_indx])
                if out_store.max < q:
                    i2excludedS[path_i+1].add(out_store_indx)
                    print(Fore.BLACK + Back.YELLOW + f"{path_id}: S{out_store.id}/{out_store_indx} out max not enough {out_store.max}<?{q} ({self.P2S_bounds[product]})" + Style.RESET_ALL)
                    feasible = False
                    break

            # Add I/O tasks to stores.
            in_store.out_tasks.append(task_id)
            if out_store_indx is not None:
                out_store.in_tasks.append(task_id)
            fake_task = pd.DataFrame({'node': node,
                                    'og_line': None,
                                    'process': line['process'],
                                    'order_id': order_id,
                                    'product': product,
                                    'path_id': path_id,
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
            sim_tasks = pd.concat([sim_tasks, fake_task])

            # Check if there is some overlapping.
            db = sim_tasks[(sim_tasks['node'] == node) & (sim_tasks['start'] < line_end) & (sim_tasks['end'] > line_start)]
            if len(set(db.index) - set([task_id])):
                self.problem_found(f"CPF: overlapping tasks! {db.index} for {node} k={line_start}-{line_end} (GAP WITH first_available_line_start?)")
                feasible = False

            # Update sequences from fake tasks.
            sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, in_store_indx, in_store, sim_tasks, False)
            out_conflictive_tasks = []
            if out_store_indx is not None:
                out_sequence, out_P_sequence, out_t_sequence, out_conflicts_dict = simulate_store(self, out_store_indx, out_store, sim_tasks, False)
                out_conflictive_tasks = out_conflicts_dict['conflicts']
            if len(conflicts_dict['conflicts']) or len(out_conflictive_tasks):
                # print(Fore.YELLOW + f"{path_id}: conflictive tasks, keep on..." + Style.RESET_ALL)
                feasible = False
                # Reset phase effect.
                in_store = copy.deepcopy(sim_stores[in_store_indx])
                if out_store_indx is not None: out_store = copy.deepcopy(sim_stores[out_store_indx])
                sim_tasks = sim_tasks.drop(task_id)  # Remove the last task.
            
            w_cnt = 0
            while (not feasible and out_store_indx is not None):
                w_cnt += 1
                
                non_0_intervals = aux.get_non_0_intervals(out_store.buff_sequence[line_start:])
                intervals_0 = aux.get_0_intervals(out_store.buff_sequence[line_start:])
                # print(f" - {w_cnt}: {non_0_intervals} {intervals_0}")
                delayed = False
                if len(non_0_intervals) == 1:
                    if line_end+1 < line_start+non_0_intervals[0][0]:
                        line_start += 1
                        # print(f"shifted 1")
                        delayed = True
                    elif d < self.timespan-(line_start+non_0_intervals[0][1]+1):
                        # print(Fore.LIGHTGREEN_EX + f"{path_id}: L{line_indx} delayed {line_start}->{line_start+non_0_intervals[0][1]+1}" + Style.RESET_ALL)
                        line_start = line_start+non_0_intervals[0][1]+1
                        delayed = True
                    else:
                        print(Fore.LIGHTRED_EX + f"{path_id}: L{line_indx} no possible delay." + Style.RESET_ALL)
                        break
                elif len(non_0_intervals):
                    if line_end+1 < line_start+non_0_intervals[0][0]:
                        line_start += 1
                        # print(f"shifted 1 2")
                        delayed = True
                    else:
                        for i, interval in enumerate(non_0_intervals):
                            if i+1 < len(non_0_intervals) and not delayed:
                                next_interval = non_0_intervals[i+1]
                                if d < interval[1]-next_interval[0] and line_start < line_start+interval[1]+1:
                                    print(Fore.LIGHTGREEN_EX + f"{path_id}: L{line_indx} delayed {line_start}->{line_start+interval[1]+1}" + Style.RESET_ALL)
                                    line_start = line_start+interval[1]+1
                                    delayed = True
                if len(intervals_0) and not delayed:
                    line_start += 1
                    # print(f"shifted 1 0")
                    if out_store.max < q:
                        print(Fore.BLACK + Back.RED + f"S{out_store_indx} max not enough {out_store.max}<?{q} ({self.P2S_bounds[product]})" + Style.RESET_ALL)
                        break
                    delayed = True
                if not delayed:
                    print(f"no: out_store !?!?!?!?")
                    break

                line_end = line_start + d

                # Re-check line overlaps after store-driven shift.
                line_intervals = [(t['start'], t['end']) for _, t in sim_tasks[sim_tasks['node'] == node].sort_values('start').iterrows() if t['start'] < t['end']]
                if line_intervals:
                    adjusted = first_available_line_start(self, line_start, line_intervals, d)
                    if adjusted != line_start:
                        line_start = adjusted
                        line_end = line_start + d

                # Break if it is out of time.
                if self.timespan <= line_end:
                    print(Fore.BLACK + Back.RED + f"{path_id}: too late k={line_end}<?{self.timespan} ({line_end}) -> {path}" + Style.RESET_ALL)
                    break

                # Add I/O tasks to stores.
                in_store.out_tasks.append(task_id)
                if out_store_indx is not None:
                    out_store.in_tasks.append(task_id)
                fake_task = pd.DataFrame({'node': node,
                                        'og_line': None,
                                        'process': line['process'],
                                        'order_id': order_id,
                                        'product': product,
                                        'path_id': path_id,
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
                sim_tasks = pd.concat([sim_tasks, fake_task])

                db = sim_tasks[(sim_tasks['node'] == node) & (sim_tasks['start'] < line_end) & (sim_tasks['end'] > line_start)]
                if len(set(db.index) - set([task_id])):
                    self.warn(f"CPF 2: overlapping tasks after delay! {db.index} for {node} k={line_start}-{line_end} (GAP WITH first_available_line_start?)")
                    sim_tasks = sim_tasks.drop(task_id)
                    # Re-check line overlaps after store-driven shift.
                    line_intervals = [(t['start'], t['end']) for _, t in sim_tasks[sim_tasks['node'] == node].sort_values('start').iterrows() if t['start'] < t['end']]
                    if line_intervals:
                        adjusted = first_available_line_start(self, line_start, line_intervals, d)
                        if adjusted != line_start:
                            line_start = adjusted
                            line_end = line_start + d
                            self.warn(f"CPF 2: adjusted line start to {line_start} for {node}")

                # Update sequences from fake tasks.
                sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, in_store_indx, in_store, sim_tasks)
                out_conflicts_dict['conflicts'] = []
                if out_store_indx is not None:
                    out_sequence, out_P_sequence, out_t_sequence, out_conflicts_dict = simulate_store(self, out_store_indx, out_store, sim_tasks, False)
                if len(conflicts_dict['conflicts']) + len(out_conflicts_dict['conflicts']):
                    # print(Fore.YELLOW + f"{path_id}: conflictive tasks! next" + Style.RESET_ALL)
                    # Reset phase effect.
                    in_store = copy.deepcopy(sim_stores[in_store_indx])
                    if out_store_indx is not None: out_store = copy.deepcopy(sim_stores[out_store_indx])
                    sim_tasks = sim_tasks.drop(task_id)  # Remove the last task.
                else:
                    feasible = True
                
            if len(conflicts_dict['conflicts']):
                i2excludedS[path_i].add(in_store_indx)
            if len(out_conflicts_dict['conflicts']):
                i2excludedS[path_i+1].add(out_store_indx)

            # Save phase effect.
            if feasible:
                starts.append(line_start)
                sim_stores[in_store_indx].buff_sequence = sequence
                sim_stores[in_store_indx].P_sequence = P_sequence
                sim_stores[in_store_indx].out_tasks.append(task_id)
                if out_store_indx is not None:
                    sim_stores[out_store_indx].buff_sequence = out_sequence
                    sim_stores[out_store_indx].P_sequence = out_P_sequence
                    sim_stores[out_store_indx].in_tasks.append(task_id)
            else:
                break

    return feasible, line_end, path_id, speeds, ds, i2excludedS, starts  #list(np.array(starts)+1)
