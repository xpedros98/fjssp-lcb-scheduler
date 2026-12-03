import numpy as np

def solve_tasks(self, db, solver):  # Update and validate tasks related variables from a concrete solution.
    for task_id in db.index:
        task = db.loc[task_id]
        if type(task['start']) not in [int, np.int64]:
            order_id = task['order_id']
            order = self.curr_orders.loc[order_id]
            line_indx = int(task['node'].split('L')[1])
            line = self.lines.loc[line_indx]
            
            # Get values from solver.
            start = int(solver.Value(task['start']))
            end = int(solver.Value(task['end']))
            d = int(solver.Value(task['duration']))
            speed = int(solver.Value(task['speed']))
            q = int(solver.Value(task['quantity']))
            s_is_0 = int(solver.Value(task['bool'])) if task['bool'] is not None else (1 if not speed else 0)

            db.at[task_id, 'start'] = start
            db.at[task_id, 'end'] = end
            db.at[task_id, 'duration'] = d
            db.at[task_id, 'speed'] = speed
            db.at[task_id, 'quantity'] = q
            db.at[task_id, 'bool'] = s_is_0
            task = db.loc[task_id]

            if end < start:
                self.problem_found(f"TASK: t{task_id} end < start ({end}<?{start}).")

            # if 0 < q < order.quantity:
                # self.warn(Fore.LIGHTRED_EX + f"TASK: t{task_id} quantity < order quantity ({q}<?{order.quantity})." + Style.RESET_ALL)
            # elif order.quantity < q:
                # self.warn(Fore.RED + f"TASK: t{task_id} producing more: ({order.quantity}<?{q})." + Style.RESET_ALL)

            if d != end - start:
                self.problem_found(f"TASK: t{task_id} duration != end - start ({d}=?{end - start}).")

            if q != (end - start) * speed and self.modelling_case != 3:
                self.problem_found(
                    f"TASK: t{task_id} quantity != (end - start) * speed ({q}=?{(end - start) * speed}).")

            # if (q and not d) or (not q and d):
            #     self.problem_found(f"TASK: t{task_id} quantity n duration incoherence ({q}, {d}) {task['bool']}=?{solver.Value(task['bool']) if task['bool'] is not None else ' !?'}")
                
            if s_is_0 and speed and self.modelling_case != 3:
                self.problem_found(f"TASK: t{task_id} speed incoherence {speed}=?0 ... ({q}, {d})")
            
            if self.modelling_case in [1, 2]:
                i_sum = 0
                for k, x in enumerate(self.t2bools[task_id]):
                    self.t2bools[task_id][k] = solver.Value(x)
                    if start < end and start < k <= end and not solver.Value(x):
                        self.problem_found(f"inconsistent k={k} for t{task_id} ({start}-{end}): {x}={solver.Value(x)}.")
                    # if solver.Value(x):
                    #     print(aux.highlight(f"{x}: {solver.Value(x)}"))
                    i_sum += solver.Value(x)
                if i_sum != d:
                    self.problem_found(f"TASK: t{task_id} ints sum != duration ({i_sum}=?{d}).")

    unnecessary_changes = 0
    for store_indx, store in enumerate(self.stores):
        prev_product = None
        curr_product = None
        curr_unnecessary_changes = 0
        for k in range(len(self.S2changes[store_indx])):
            # if solver.Value(self.S2changes[store_indx][k]): print(aux.highlight(f"{self.S2changes[store_indx][k]}: {solver.Value(self.S2changes[store_indx][k])}"))
            self.S2changes[store_indx][k] = solver.Value(self.S2changes[store_indx][k])
                
            # Products checking.
            for i, product in enumerate(store.products):
                self.S2products[store_indx][k][i] = solver.Value(self.S2products[store_indx][k][i])
                if solver.Value(self.S2products[store_indx][k][i]):
                    curr_product = product

            if 1 < sum(self.S2products[store_indx][k]):
                self.problem_found(f"inconsistent product sum for S{store_indx} at {k} ({sum(self.S2products[store_indx][k])}=?1) from {self.S2products[store_indx][k]} knowing {self.og_stores[store_indx].initial_stock} u. of {self.og_stores[store_indx].initial_product}.")

            if k and self.S2changes[store_indx][k] and prev_product == curr_product:
                curr_unnecessary_changes += 1
            prev_product = curr_product
        if curr_unnecessary_changes:
            print(f"There are {curr_unnecessary_changes} unnecessary product changes in S{store_indx}.")
        unnecessary_changes += curr_unnecessary_changes
    
    if len(self.S2changes.values()):
        self.warn(f"Unnecessary product changes = {unnecessary_changes}/{len(self.S2changes.values())} ({unnecessary_changes/len(self.S2changes.values())*100} %).")
    return db
