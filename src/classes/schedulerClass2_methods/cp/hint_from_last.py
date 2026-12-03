import collections
import pandas as pd

from src import auxiliar as aux

def hint_from_last(self):  # Perform the hinting for the variables related to tasks.
    already_computed_tasks = collections.defaultdict(list)
    last_tasks = self.pop['tasks'][-1]
    prev_case = self.pop['modelling_case'][-1] if len(self.pop['modelling_case']) else None
    prev_was_buffered = (
        prev_case in (1, 2)
        and (len(self.pop['tasks']) - 1) not in self.quick_indexes
        and len(self.pop['tasks'][-1])
    )
    if prev_was_buffered:
        last_t2bools = self.pop['t2bools'][-1]
    # HIH source (mode 9): HIH uses one path per order, so the tasks of the other admitted paths of a
    # placed order are hinted inactive; this completes the hint. Buffer flags are not hinted (HIH has
    # no CP buffer variables, and its residue removals have no counterpart in the model).
    from_hih = (len(self.pop['tasks']) - 1) in self.quick_indexes
    hih_orders = set(last_tasks['order_id']) if from_hih and len(last_tasks.index) else set()
    zeroed_cnt = 0
    no_match_cnt = 0
    for task_id, task in self.tasks.iterrows():
        eq_task = last_tasks[(last_tasks['order_id'] == task['order_id']) &
                                (last_tasks['path_id'] == task['path_id']) &
                                (last_tasks['phase_indx'] == task['phase_indx']) &
                                (last_tasks['node'] == task['node'])]
        if len(eq_task.index) == 1 and not len(already_computed_tasks[eq_task.index[0]]):
            already_computed_tasks[eq_task.index[0]].append(task_id)
            self.model.AddHint(task['start'], eq_task['start'].values[0])
            self.model.AddHint(task['end'], eq_task['end'].values[0])
            self.model.AddHint(task['duration'], eq_task['duration'].values[0])
            self.model.AddHint(task['speed'], eq_task['speed'].values[0])
            self.model.AddHint(task['quantity'], eq_task['quantity'].values[0])
        elif 1 < len(eq_task.index):
            eq_task2 = eq_task[eq_task['quantity'] == eq_task['quantity'].max()]
            if len(eq_task2.index) == 1 and not len(already_computed_tasks[eq_task2.index[0]]):
                already_computed_tasks[eq_task2.index[0]].append(task_id)
                self.model.AddHint(task['start'], eq_task2['start'].values[0])
                self.model.AddHint(task['end'], eq_task2['end'].values[0])
                self.model.AddHint(task['duration'], eq_task2['duration'].values[0])
                self.model.AddHint(task['speed'], eq_task2['speed'].values[0])
                self.model.AddHint(task['quantity'], eq_task2['quantity'].values[0])
            else:
                self.problem_found(f"yaaaa: task:\n{task}\neq_task:\n{eq_task}\neq_task2:\n{eq_task2}")
        elif task['order_id'] in hih_orders:
            for v in ('quantity', 'speed', 'duration'):
                self.model.AddHint(task[v], 0)
            zeroed_cnt += 1
        else:
            no_match_cnt += 1

        if prev_was_buffered:
            for k, x in enumerate(self.t2bools[task_id]):
                # Flags outside a task's feasible window are constants: nothing to hint.
                if not isinstance(x, int) and k < len(last_t2bools[task_id]):
                    self.model.AddHint(x, last_t2bools[task_id][k])

    if no_match_cnt:
        aux.timed_print(f"hint_from_last: {no_match_cnt} task(s) had no equivalent in the previous solution.")
    if from_hih:
        aux.timed_print(f"hint_from_last (HIH): {len(already_computed_tasks)} task(s) hinted from HIH, {zeroed_cnt} hinted inactive.")
    if from_hih and any(self.S2drains.values()):
        # HIH REM task (in_store b, end k) = drain of buffer b in slot k.
        rems = last_tasks[(last_tasks['process'] == self.remove_process) & (0 < last_tasks['quantity'])]
        rem_q = collections.defaultdict(int)
        for _, t in rems.iterrows():
            rem_q[(int(t['in_store']), int(t['end']))] += int(t['quantity'])
        hinted = over_cap = 0
        for store_indx, drains in self.S2drains.items():
            for k, r, rho in drains:
                q = rem_q.pop((store_indx, k), 0)
                if self.S2drain_cap.get(store_indx, 0) < q:
                    over_cap += 1
                    q = 0
                self.model.AddHint(rho, 1 if q else 0)
                self.model.AddHint(r, q)
                hinted += bool(q)
        aux.timed_print(f"hint_from_last (HIH): {hinted}/{len(rems)} REM task(s) hinted as drains"
                        f"{f', {over_cap} above the drain cap' if over_cap else ''}"
                        f"{f', {len(rem_q)} on buffers without drains' if rem_q else ''}.")
    aux.timed_print("Tasks hinted.")

    if prev_was_buffered:
        last_S2changes = self.pop['S2changes'][-1]
        last_S2products = self.pop['S2products'][-1]

        for store_indx, store in enumerate(self.stores):
            for k in range(len(self.S2changes[store_indx])):
                try:
                    self.model.AddHint(self.S2changes[store_indx][k], last_S2changes[store_indx][k])

                    # Products hint.
                    for i in range(len(self.S2products[store_indx][k])):
                        self.model.AddHint(self.S2products[store_indx][k][i], last_S2products[store_indx][k][i])
                except IndexError as ie:
                    print(ie)
                    pass

        aux.timed_print("Stores also hinted.")
