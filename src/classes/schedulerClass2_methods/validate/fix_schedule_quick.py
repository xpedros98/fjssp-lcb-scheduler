"""AHA repair (Method 1): remove every order with a conflicting task and re-insert it with HIH.

1. Every order with at least one task in a buffer conflict (capacity, missing stock, product mix or
   product change without emptying) is removed completely; all other tasks stay fixed.
2. The removed orders are re-inserted one by one in HIH order, with HIH's insertion
   (pre_processing/paths/quick_schedule.insert_order): earliest-finishing admitted path, fastest
   admissible speeds, precedence, machine gaps and buffer simulation.
3. The repaired schedule is validated on every buffer and machine. It is committed as
   'FEAS k/n' only if all orders are placed with no conflict and no overlap; otherwise as
   'INCOMPLETE k/n' (orders missing) or 'INFEAS' (conflicts or overlaps remain), never as feasible.
"""
import time
import collections
from colorama import Fore, Style
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping
from src.classes.schedulerClass2_methods.pre_processing.paths.quick_schedule import hih_order, insert_order, commit_heuristic


def fix_schedule_quick(self, report, solved_tasks):
    t0 = time.time()
    self.reset_tasks()

    feas_tasks = solved_tasks[0 < solved_tasks['quantity']].copy()
    conflictive = [t for t, stores in report.items() if t != 'conflicts' and len(stores) and t in feas_tasks.index]
    orders2fix = set(feas_tasks.loc[conflictive, 'order_id'])
    kept = feas_tasks[~feas_tasks['order_id'].isin(orders2fix)]
    print(f"AHA: {len(conflictive)} conflictive tasks -> {len(orders2fix)} orders removed; "
          f"{len(kept.index)}/{len(feas_tasks.index)} tasks kept.")

    # Kept tasks, renumbered, registered in their buffers.
    self.tasks = kept.reset_index(drop=True)
    for task_id, task in self.tasks.iterrows():
        self.stores[int(task['in_store'])].out_tasks.append(task_id)
        if task['out_store'] is not None and task['out_store'] == task['out_store']:
            self.stores[int(task['out_store'])].in_tasks.append(task_id)
    if len(self.tasks.index):
        for store_indx, store in enumerate(self.stores):
            sequence, P_sequence, t_sequence, _ = simulate_store(self, store_indx, store, self.tasks)
            store.buff_sequence, store.P_sequence, store.t_sequence = sequence, P_sequence, t_sequence

    # Objective terms of the kept tasks (the re-inserted ones are added by insert_order).
    for _, t in self.tasks[self.tasks['process'] != self.remove_process].iterrows():
        delivery = self.og_orders.loc[t['order_id'], 'delivery']
        self.total_cost += int(t['duration']) * self.og_lines.loc[int(t['node'].split('L')[1])]['cost']
        self.start_del_diffs += delivery - int(t['start'])
        self.starts_sum += int(t['start'])

    # Re-insert the removed orders with HIH.
    paths_cnt = 0
    missing = []
    for order_id, order in hih_order(self, self.curr_orders.loc[list(orders2fix)]).iterrows():
        path_id, n = insert_order(self, order_id, order, 'AHA')
        paths_cnt += n
        if path_id is None:
            missing.append(order_id)

    # Validate the whole repaired schedule.
    initial = set(aux.get_all_dict_values(self.P2initial_stores))
    conflicts = set()
    for store_indx, store in enumerate(self.stores):
        if store_indx not in initial:
            conflicts |= set(simulate_store(self, store_indx, store, self.tasks, False)[3]['conflicts'])
    nov = collections.defaultdict(list)
    for _, t in self.tasks[0 < self.tasks['quantity']].iterrows():
        if t['start'] < t['end']:
            nov[t['node']].append((int(t['start']), int(t['end'])))
    overlaps = check_overlapping(nov)

    n_all = len(self.curr_orders.index)
    placed = n_all - len(missing)
    if conflicts or overlaps:
        status = f" INFEAS {placed}/{n_all}"
        self.problem_found(f"AHA: repaired schedule still has {len(conflicts)} conflictive tasks and overlaps {dict(overlaps) if overlaps else {}}")
    elif missing:
        status = f" INCOMPLETE {placed}/{n_all}"
        self.warn(f"AHA could not re-insert orders {missing}.")
    else:
        status = f" FEAS {placed}/{n_all}"
    self.aha_stats = {'removed_orders': len(orders2fix), 'missing_orders': missing, 'conflicts': len(conflicts),
                      'overlaps': bool(overlaps), 'paths_checked': paths_cnt, 'time_s': round(time.time() - t0, 2)}
    print(f"{Fore.CYAN}AHA:{Style.RESET_ALL} {status.strip()} ; iterated_paths={paths_cnt} ; {self.aha_stats}")
    commit_heuristic(self, "Fix", status, t0)
