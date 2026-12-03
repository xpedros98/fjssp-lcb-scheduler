"""Shared buffer layer of the FJSSP-LCB model (used by Method 2 and Method 3).

Implements, for every used non-initial buffer b and slot k:
  - level bounds            0 <= x_bk <= u_b
  - one product per slot    ExactlyOne(beta_b.k)
  - product change          lambda_bk => x_b,k-1 == 0      (emptied during the PREVIOUS slot)
                            not lambda_bk => beta_b.k == beta_b.k-1
                            lambda_bk and beta_br,k-1 => not beta_brk
  - material balance        x_bk = x_b,k-1 + sum_in inc - sum_out inc
  - activity/product link   theta_ik => beta_b,r(i),k

Increments use enforcement literals (linear), not multiplication constraints:
  inc_ik == s_i   if theta_ik ;   inc_ik == 0   otherwise.
Committed (held) tasks of the incremental method contribute constants.

Residue drains (single monolithic model, automatic_mode 9, only):
  x_bk = ... - r_bk ,   0 <= r_bk <= R_b * rho_bk ,   rho_bk => x_bk == 0 ,   sum_b rho_bk <= 1
A drain empties the buffer (the REM task of HIH), one per slot (single removal line), and removes at most
R_b = the largest speed of the lines that consume from b (less than one slot of the consuming stage, i.e.
a residue). Methods 2 and 3 do not need it: the simulator adds the REM tasks between sub-models.
"""
import collections

from colorama import Fore, Style
from src import auxiliar as aux

# Objective terms are bound to user weights by NAME (not by dict order).
TERM_INDEX = {'time': 0, 'makespan': 0, 'cost': 1, 'freshness': 2,
              'lines': 3, 'starts': 4, 'quantities': 5, 'quantity': 5}
N_TERMS = 6


def weighted_objective(self):
    """Weighted sum of self.terms using the weight names (see TERM_INDEX)."""
    total = 0
    for name, w in self.weights.items():
        if name not in TERM_INDEX:
            self.problem_found(f"objective: unknown weight key '{name}' (valid: {sorted(TERM_INDEX)})")
            continue
        total += w * self.terms[TERM_INDEX[name]]
    return total


def activity_flags(self, cnt, start_var, end_var, duration_var, k_lo, k_hi):
    """theta_ik for k in [0, timespan]; Boolean variables only inside the feasible window
    [k_lo, k_hi] (a task can only be active at k with start < k <= end), constant 0 elsewhere.
    theta => start < k <= end, plus sum(theta) == duration (exact characterization)."""
    flags = []
    window = []
    for k in range(self.timespan + 1):
        if k_lo <= k <= k_hi:
            b = self.model.NewBoolVar(f"t{cnt}_{k}")
            self.model.Add(start_var < k).OnlyEnforceIf(b)
            self.model.Add(k <= end_var).OnlyEnforceIf(b)
            flags.append(b)
            window.append(b)
        else:
            flags.append(0)
    self.model.Add(sum(window) == duration_var)
    self.boolean_cnt += len(window)
    self.constr_cnt += 2 * len(window) + 1
    return flags


def _increment(self, task, theta, sign, P_bool):
    """Signed contribution of a task to a buffer at one slot (None if it cannot contribute)."""
    speed = task['speed']
    if isinstance(theta, int):  # constant flag: committed task or outside the window
        if not theta:
            return None
        if self.model_with_product_alloc:
            self.model.Add(P_bool == 1)
            self.constr_cnt += 1
        return sign * int(speed)
    line =self.lines.loc[int(task['node'].split('L')[1])]
    inc = self.model.NewIntVar(0, int(line['speed']), f"inc_{theta}")
    self.model.Add(inc == speed).OnlyEnforceIf(theta)
    self.model.Add(inc == 0).OnlyEnforceIf(theta.Not())
    if self.model_with_product_alloc:
        self.model.AddImplication(theta, P_bool)
    self.continuous_cnt += 1
    self.constr_cnt += 3
    return sign * inc


def model_drains(self):
    """Residue drains live inside the model only in the single monolithic solve (mode 9)."""
    return self.automatic_mode == 9 and bool(self.removing_flag) and self.modelling_case == 1


def _drain_cap(self, store, contributors):
    """R_b: largest speed of the lines consuming from the buffer (0 if nothing consumes from it)."""
    speeds = [int(self.lines.loc[int(task['node'].split('L')[1])]['speed'])
              for _, task, sign, _ in contributors if sign < 0]
    return min(max(speeds, default=0), int(store.max))


def add_buffer_dynamics(self):
    """Build the buffer layer over self.tasks / self.stores / self.t2bools."""
    initial_stores = aux.get_all_dict_values(self.P2initial_stores)
    print(Fore.MAGENTA + self.blankspaces + f"Avoided buffers: {sorted(initial_stores)}" + Style.RESET_ALL)
    drains = model_drains(self)
    k2drain_bools = collections.defaultdict(list)

    for store_indx, store in enumerate(self.stores):
        store_node = f"S{store_indx}"
        if not (store_node in self.nodes_use_cnt and self.nodes_use_cnt[store_node] and store_indx not in initial_stores):
            continue
        if not len(store.products):
            self.problem_found(f"buffers: S{store_indx} has no products.")
            continue

        # Task lists with their sign, product and the product index in this buffer (checked once).
        contributors = []
        for sign, task_ids in ((1, store.in_tasks), (-1, store.out_tasks)):
            for task_id in task_ids:
                if task_id not in self.tasks.index:
                    continue
                task = self.tasks.loc[task_id]
                product = self.og_orders.loc[task['order_id']]['product']
                if product not in store.products:
                    line_indx = int(task['node'].split('L')[1])
                    self.problem_found(f"buffers: S{store.id}/{store_indx} <-> t{task_id} (L{line_indx}) deal with different products ({product}).")
                    continue
                contributors.append((task_id, task, sign, store.products.index(product)))

        x_prev = int(store.initial_stock)
        cap = _drain_cap(self, store, contributors) if drains else 0
        self.S2drain_cap[store_indx] = cap
        if self.model_with_product_alloc:
            P_prev = [0] * len(store.products)
            if store.initial_product in store.products:
                P_prev[store.products.index(store.initial_product)] = 1
            else:  # empty buffer: any product may enter after a (free) change
                P_prev[0] = 1

        for k in range(self.timespan + 1):  # k = timespan included: theta_ik exists for k in [0, timespan] (a task may end at t^d)
            x = self.model.NewIntVar(0, store.max, f"x_S{store_indx}_{k}")
            store.buff_sequence[k] = x
            self.continuous_cnt += 1

            if self.model_with_product_alloc:
                change = self.model.NewBoolVar(f"bChange_S{store_indx}_{k}")
                self.S2changes[store_indx].append(change)
                # Product change only if the buffer was empty at the end of the previous slot.
                if isinstance(x_prev, int):
                    if x_prev != 0:
                        self.model.AddBoolOr([change.Not()])
                else:
                    self.model.Add(x_prev == 0).OnlyEnforceIf(change)
                P = [self.model.NewBoolVar(f"bP{p}_S{store_indx}_{k}") for p in store.products]
                for i in range(len(P)):
                    if isinstance(P_prev[i], int):
                        if P_prev[i]:
                            self.model.Add(P[i] == 1).OnlyEnforceIf(change.Not())
                            self.model.Add(P[i] == 0).OnlyEnforceIf(change)
                        else:
                            self.model.Add(P[i] == 0).OnlyEnforceIf(change.Not())
                    else:
                        self.model.Add(P[i] == P_prev[i]).OnlyEnforceIf(change.Not())
                        self.model.AddBoolOr([change.Not(), P_prev[i].Not(), P[i].Not()])
                self.model.AddExactlyOne(P)
                self.S2products[store_indx].append(P)
                self.boolean_cnt += 1 + len(P)
                self.constr_cnt += 2 + 2 * len(P)

            terms = [x_prev]
            for task_id, task, sign, p_idx in contributors:
                theta = self.t2bools[task_id][k]
                P_bool = P[p_idx] if self.model_with_product_alloc else 1
                inc = _increment(self, task, theta, sign, P_bool)
                if inc is not None:
                    terms.append(inc)

            if cap and 0 < k:  # residue drain: a REM task in slot k (start k-1, end k)
                rho = self.model.NewBoolVar(f"bDrain_S{store_indx}_{k}")
                r = self.model.NewIntVar(0, cap, f"rDrain_S{store_indx}_{k}")
                self.model.Add(r <= cap * rho)
                self.model.Add(x == 0).OnlyEnforceIf(rho)
                terms.append(-r)
                self.S2drains[store_indx].append((k, r, rho))
                k2drain_bools[k].append(rho)
                self.boolean_cnt += 1
                self.continuous_cnt += 1
                self.constr_cnt += 2

            self.model.Add(x == sum(terms))
            self.constr_cnt += 1
            x_prev = x
            if self.model_with_product_alloc:
                P_prev = P

    for k, rhos in k2drain_bools.items():  # single removal line: one drain per slot
        if 1 < len(rhos):
            self.model.AddAtMostOne(rhos)
            self.constr_cnt += 1
    if drains:
        aux.timed_print(f"Residue drains: {sum(len(v) for v in self.S2drains.values())} slot variables "
                        f"over {sum(1 for v in self.S2drains.values() if v)} buffers.")
    aux.timed_print("Buffer dynamics defined" + (" with product allocation." if self.model_with_product_alloc else "."))


def drains_to_rem_tasks(self, solved_tasks, solver):
    """Turn the solved residue drains into REM tasks (one per active drain), attributed to the order of the
    last task that fed the buffer before the drain. Returns the tasks with the REM rows appended."""
    from src.classes.schedulerClass2_methods.cp.add_remove_task import add_remove_task
    added = 0
    for store_indx, drains in self.S2drains.items():
        feeders = solved_tasks[(solved_tasks['out_store'] == store_indx) & (0 < solved_tasks['quantity'])]
        for k, r, rho in drains:
            q = int(solver.Value(r))
            if not q:
                continue
            before = feeders[feeders['start'] < k]
            if not len(before.index):
                self.warn(f"drain of {q} from S{store_indx} at k={k} has no feeding task; skipped.")
                continue
            src = before.sort_values('start').iloc[-1]
            order_id = src['order_id']
            task_id = max([*solved_tasks.index, *self.tasks.index, -1]) + 1
            solved_tasks, _, _ = add_remove_task(self, solved_tasks, task_id, store_indx, q, k - 1, order_id,
                                                 self.og_orders.loc[order_id]['product'], src['path_id'],
                                                 src['phase_indx'], d=1, overflow='allow')
            added += 1
    aux.timed_print(f"Residue drains: {added} REM task(s) from the model.")
    return solved_tasks
