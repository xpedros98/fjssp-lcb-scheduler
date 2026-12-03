import math
import pandas as pd
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.validate.simulate import simulate_solution, simulate_store
from src.classes.schedulerClass2_methods.cp.add_remove_task import add_remove_task

def grid_speed(self, speed, base_Ts, Ts):
    """Line capacity per slot at Ts from a capacity per base_Ts.
    Default: floor(speed * Ts / base_Ts). With ts_rate_grid_flag: the capacity at the finest Ts
    (self.ts_fine) times Ts / ts_fine, so a coarse grid never allows a rate that the finer grids
    cannot reproduce exactly (loss below one unit per fine slot)."""
    if getattr(self, 'ts_rate_grid_flag', 0) and Ts % self.ts_fine == 0:
        return max(1, int(math.floor(speed * self.ts_fine / base_Ts))) * (Ts // self.ts_fine)
    return max(1, int(math.floor(speed * Ts / base_Ts)))


def rate_step(self):
    """Step of the rate grid at the current Ts: with ts_rate_grid_flag every rate is a multiple of
    Ts / ts_fine, so a task splits exactly (same quantity and times) on every finer Ts; else 1."""
    if getattr(self, 'ts_rate_grid_flag', 0) and self.Ts % self.ts_fine == 0:
        return self.Ts // self.ts_fine
    return 1


def update_Ts(self, next_Ts, tasks_db=None):  # Update the Ts for the CURR orders' dates and lines' speeds.
    aux.timed_print(f"Updating Ts from {self.Ts} to {aux.highlight(next_Ts)}")

    # Lazy fallback: if initialize() didn't snapshot (e.g. older entry path), capture now while Ts is still factory_data_Ts.
    if self.factory_og_orders is None:
        if self.Ts != self.factory_data_Ts:
            self.warn(f"update_Ts: no factory snapshot and Ts={self.Ts} != factory_data_Ts={self.factory_data_Ts}; "
                      f"orders/lines may already be rescaled — round-trips will not be exact.")
        self.factory_og_orders = self.og_orders.copy()
    if self.factory_og_lines is None:
        self.factory_og_lines = self.og_lines.copy()

    # Always rescale from the frozen factory snapshot (taken at factory_data_Ts), NOT from the current mutated og_*.
    # Otherwise a round-trip factory_Ts -> T_trial -> factory_Ts loses information via floor/ceil rounding.
    base_Ts = self.factory_data_Ts
    # Iterate the CURRENT og_orders, not the snapshot. With per-group reslicing (new_main does
    # og_orders = raw_orders.loc[group]) og_orders is a subset of the snapshot: iterating the
    # snapshot would write rows for orders outside the group and skip none of the group's own.
    # For each current order we rescale from its immutable factory base (no floor/ceil drift
    # across Ts round-trips); a split-off id missing from the snapshot falls back to its current
    # value scaled from the current Ts so it is never left at a stale scale.
    for order_id in self.og_orders.index:
        if order_id in self.factory_og_orders.index:
            src, src_Ts = self.factory_og_orders.loc[order_id], base_Ts
        else:
            src, src_Ts = self.og_orders.loc[order_id], self.Ts
        self.og_orders.at[order_id, 'request']  = int(math.floor(src['request']  * src_Ts / next_Ts))
        self.og_orders.at[order_id, 'delivery'] = int(math.ceil( src['delivery'] * src_Ts / next_Ts))

    self.timespan = max(self.og_orders['delivery'])
    self.curr_orders = self.og_orders.copy()

    for line_indx, line in self.factory_og_lines.iterrows():
        if getattr(self, 'ts_rate_grid_flag', 0):
            self.og_lines.at[line_indx, 'speed'] = grid_speed(self, line['speed'], base_Ts, next_Ts)
        else:  # campaign rule, unchanged (same operation order, same float rounding)
            self.og_lines.at[line_indx, 'speed'] = max(1, int(math.floor(line['speed'] / base_Ts * next_Ts)))

    self.lines = self.og_lines.copy()

    if tasks_db is not None:
        tasks_db = _reexpress_committed(self, tasks_db, next_Ts)

    self.Ts = next_Ts
    return tasks_db


def _none(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _reexpress_committed(self, tasks_db, next_Ts):
    """Re-express the committed schedule on the grid of next_Ts (self.Ts is still the old one).

    1. Every task gets the new-grid interval that contains its old real-time interval
       (start floored, end ceiled), so no committed activity is moved earlier.
    2. Rates and quantities are recomputed per job path, last stage first: each task delivers at
       least its former quantity and at least what its successor needs (flow continuity of the
       model), at a rate within the machine and adjacent-buffer bounds (the duration is extended
       if needed). Nothing is dropped.
    3. Tasks are placed in their committed order, keeping the start/end offsets of each stage
       with respect to its predecessor; a task is delayed only if its machine is still busy or
       the job is not released yet (exact for an integer Ts ratio).
    4. Residue removals are rebuilt for every chain, including chains whose later stages are
       inactive (all their output is residue); then the simulator verifies every buffer.
       Conflicts are reported (warning) and recorded in self.Ts_update_log.
    This is not a re-optimization and never moves a task earlier: the machine, route, product,
    sequence and quantity of every committed task are kept. Improving committed tasks is the
    job of the task refinement (validate/refine.py) only."""
    r = self.Ts / next_Ts  # new slots per old slot
    REM = self.remove_process
    held = tasks_db[(0 < tasks_db['quantity']) & (tasks_db['process'] != REM)].copy()
    if not len(held.index):
        return held
    old = held[['start', 'end', 'quantity']].copy()

    # 1. Containing interval on the new grid.
    for tid in held.index:
        st = int(math.floor(old.at[tid, 'start'] * r + 1e-9))
        en = max(st + 1, int(math.ceil(old.at[tid, 'end'] * r - 1e-9)))
        held.at[tid, 'start'], held.at[tid, 'end'], held.at[tid, 'duration'] = st, en, en - st

    # 2. Rates and quantities, last stage first.
    for (_, _), grp in held.groupby(['order_id', 'path_id']):
        need_next = 0
        for tid in grp.sort_values('phase_indx', ascending=False).index:
            t = held.loc[tid]
            need = max(int(old.at[tid, 'quantity']), need_next)
            line = self.lines.loc[int(t['node'].split('L')[1])]
            cap = int(line['speed'])
            for col in ('in_store', 'out_store'):
                if not _none(t[col]):
                    cap = min(cap, int(self.stores[int(t[col])].max))
            d = int(t['duration'])
            if cap < math.ceil(need / d):
                d = int(math.ceil(need / cap))
            s = int(math.ceil(need / d))
            held.at[tid, 'duration'], held.at[tid, 'speed'], held.at[tid, 'quantity'] = d, s, d * s
            held.at[tid, 'end'] = int(held.at[tid, 'start']) + d
            need_next = d * s

    # 3. Placement: committed order per machine and the relative timing of each job's stages.
    #    Committed tasks are constants in later sub-models (only machine occupancy and buffers
    #    use them), so the model's precedence rule is not re-applied: a stage keeps its start and
    #    end offsets with respect to its predecessor, mapped to the new grid, and material
    #    availability is verified by the buffer simulation (step 4). With an integer Ts ratio the
    #    mapping is exact and a task only moves if its machine is still busy.
    chain = {}
    for tid, t in held.iterrows():
        chain[(t['order_id'], t['path_id'], int(t['phase_indx']))] = tid
    machine_end = {}
    shifted = 0
    for tid in held.sort_values(by=['start', 'phase_indx']).index:
        t = held.loc[tid]
        d = int(t['duration'])
        lb = max(int(t['start']), int(self.og_orders.loc[t['order_id'], 'request']) if t['order_id'] in self.og_orders.index else 0)
        pred = chain.get((t['order_id'], t['path_id'], int(t['phase_indx']) - 1))
        if pred is not None:
            p = held.loc[pred]
            off_s = int(math.floor((old.at[tid, 'start'] - old.at[pred, 'start']) * r + 1e-9))
            off_e = int(math.floor((old.at[tid, 'end'] - old.at[pred, 'end']) * r + 1e-9))
            lb = max(lb, int(p['start']) + off_s, int(p['end']) + off_e - d)
        lb = max(lb, machine_end.get(t['node'], 0))
        if lb != int(t['start']):
            shifted += 1
        held.at[tid, 'start'], held.at[tid, 'end'] = lb, lb + d
        machine_end[t['node']] = lb + d

    # Horizon: hold the re-expressed schedule plus one slot for its residue removals (recorded).
    horizon_before = self.timespan
    need_end = int(held['end'].max()) + 3
    if self.timespan < need_end:
        self.timespan = need_end

    # 4. Residue removals, for every chain (complete or not): what a stage puts into its output
    #    buffer and the next stage of the same path does not take (all of it if that stage is
    #    inactive) is removed once the stage has ended, at the mapped time of the former removal
    #    if there was one. Then every buffer is verified.
    for store in self.stores:
        store.in_tasks, store.out_tasks = [], []
    for tid, t in held.iterrows():
        if not _none(t['in_store']):
            self.stores[int(t['in_store'])].out_tasks.append(tid)
        if not _none(t['out_store']):
            self.stores[int(t['out_store'])].in_tasks.append(tid)
    old_rem = tasks_db[(tasks_db['process'] == REM) & (0 < tasks_db['quantity'])]
    old_rem_k = {}
    for _, t in old_rem.iterrows():
        key = (t['order_id'], t['path_id'], int(t['in_store']))
        old_rem_k[key] = min(old_rem_k.get(key, 10 ** 9), int(math.floor(t['start'] * r + 1e-9)))
    held = held.sort_values(by=['order_id', 'path_id', 'phase_indx'])
    next_id = max([*tasks_db.index, *self.tasks.index, -1]) + 1
    n_rem = 0
    for (oid, pid), grp in held.groupby(['order_id', 'path_id']):
        by_phase = {int(t['phase_indx']): (tid, t) for tid, t in grp.iterrows()}
        for ph, (tid, t) in sorted(by_phase.items()):
            if _none(t['out_store']):
                continue
            b = int(t['out_store'])
            nxt = by_phase.get(ph + 1)
            taken = int(nxt[1]['quantity']) if nxt is not None and not _none(nxt[1]['in_store']) and int(nxt[1]['in_store']) == b else 0
            residue = int(t['quantity']) - taken
            if residue <= 0:
                continue
            k = max(int(t['end']) + 1, old_rem_k.get((oid, pid, b), 0))
            held, _, _ = add_remove_task(self, held, next_id, b, residue, k, oid, t['product'], pid, ph, d=1, overflow='allow')
            next_id += 1
            n_rem += 1
    if self.timespan <= int(held['end'].max()):
        self.timespan = int(held['end'].max()) + 1
    flag = self.removing_flag
    self.removing_flag = 0  # removals are built above; the simulator only updates and checks the buffers
    try:
        held = simulate_solution(self, held, False)
    finally:
        self.removing_flag = flag
    initial = set(aux.get_all_dict_values(self.P2initial_stores))
    conflicts = set()
    for s_idx, store in enumerate(self.stores):
        if s_idx not in initial:
            conflicts |= set(simulate_store(self, s_idx, store, held, False)[3]['conflicts'])
    extra_q = int((held[held['process'] != REM]['quantity'].sum()) - old['quantity'].sum())
    stats = {'from_Ts': self.Ts, 'to_Ts': next_Ts, 'tasks': len(old.index), 'shifted': shifted,
             'extra_quantity': extra_q, 'horizon_before': horizon_before, 'horizon_after': self.timespan,
             'removals': n_rem, 'conflicts': len(conflicts)}
    if not hasattr(self, 'Ts_update_log'):
        self.Ts_update_log = []
    self.Ts_update_log.append(stats)
    if conflicts:
        self.warn(f"update_Ts: re-expressed schedule has {len(conflicts)} conflictive tasks {sorted(conflicts)[:10]} ({stats})")
    aux.timed_print(f"update_Ts: committed schedule re-expressed {self.Ts}->{next_Ts} s: {stats}")
    return held


def change_Ts_holding(self, target_Ts, committed):
    """Move to target_Ts carrying the committed schedule; keep the current Ts if it cannot be held.

    Returns (rescaled_tasks, applied). A Ts change is applied only if the committed schedule can
    be re-expressed on the new grid without buffer conflicts; otherwise the change is undone
    (orders and lines are rescaled back from the factory snapshot, so the undo is exact), the
    entry is marked 'undone' in Ts_update_log, and the caller keeps working at the current Ts."""
    prev_Ts = self.Ts
    rescaled = update_Ts(self, target_Ts, committed.copy())
    if self.Ts_update_log and self.Ts_update_log[-1].get('conflicts'):
        self.warn(f"Ts {prev_Ts}->{target_Ts} would put the committed schedule in conflict; kept Ts={prev_Ts}.")
        self.Ts_update_log[-1]['undone'] = True
        update_Ts(self, prev_Ts)
        return None, False
    return rescaled, True
