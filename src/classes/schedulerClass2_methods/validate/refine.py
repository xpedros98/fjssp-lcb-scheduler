"""Task refinement of the incremental method (run after every iteration when live_fix_flag=1).

For every executed task (committed or new), earliest first, try to finish it earlier by:
  1. running it at the fastest admissible rate that delivers EXACTLY the same quantity
     (the duration is shortened only if the quantity divides evenly into fewer slots at a rate
     allowed by the machine and adjacent buffers), so quantities and residues never change;
  2. moving it to the earliest start that respects the non-blocking (or blocking) precedence
     with its predecessor and successor, machine non-overlap, the job window
     [release, due - 5] (the horizon is never extended) and buffer feasibility
     (capacity, single product, emptied before a product change), checked by re-simulating
     the affected buffers with all existing tasks, including residue-removal tasks;
  3. if the output buffer blocks the move, re-assigning it to another buffer of an admitted
     path of the same order (same machines, only that buffer differs); the residue-removal
     tasks of that chain on that buffer follow the re-assignment.
A change is accepted only if the task ends strictly earlier and creates no new conflict.
Passes repeat until nothing improves (or limits are hit). The refined schedule is then
validated on every buffer and machine; if a new conflict or overlap appears, or the
makespan worsens, the original schedule is kept.
"""
import math
import time
import collections
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store
from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping


def _store_idx(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and math.isnan(v):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _makespan(tasks, rem):
    act = tasks[(tasks['quantity'] > 0) & (tasks['process'] != rem)]
    return int(act['end'].max() - act['start'].min()) if len(act.index) else 0


def _all_conflicts(self, tasks, initial):
    out = set()
    for s, store in enumerate(self.stores):
        if s in initial:
            continue
        _, _, _, cd = simulate_store(self, s, store, tasks, False)
        out |= set(cd['conflicts'])
    return out


def _overlaps(tasks):
    nov = collections.defaultdict(list)
    for _, r in tasks[tasks['quantity'] > 0].iterrows():
        if r['start'] < r['end']:
            nov[r['node']].append((int(r['start']), int(r['end'])))
    return check_overlapping(nov)


def refine_schedule(self, tasks):
    t0 = time.time()
    max_passes = getattr(self, 'live_fix_max_passes', 10)
    time_cap = getattr(self, 'live_fix_time_cap_s', 120)
    REM, DEL = self.remove_process, self.pick_up_process
    initial = set(aux.get_all_dict_values(self.P2initial_stores))

    original_tasks = tasks.copy()
    original_regs = [(list(s.in_tasks), list(s.out_tasks)) for s in self.stores]
    work = tasks.copy()
    mk_before = _makespan(work, REM)
    conf_start = _all_conflicts(self, work, initial)

    def chain(order_id, path_id):
        db = work[(work['order_id'] == order_id) & (work['path_id'] == path_id) &
                  (work['quantity'] > 0) & (work['process'] != REM)]
        return {int(r['phase_indx']): tid for tid, r in db.iterrows()}

    def machine_free(node, st, en, exclude):
        db = work[(work['node'] == node) & (work['quantity'] > 0) & (work.index != exclude)]
        return not any(int(r['start']) < en and st < int(r['end']) for _, r in db.iterrows() if r['start'] < r['end'])

    def conflicts(stores):
        out = set()
        for s in stores:
            if s is None or s in initial:
                continue
            _, _, _, cd = simulate_store(self, s, self.stores[s], work, False)
            out |= set(cd['conflicts'])
        return out

    def alternatives(order_id, path_id, phase):
        """Admitted paths of the order identical to the current one except the output buffer of `phase`."""
        cur = self.paths.loc[path_id]
        lines_cur, stores_cur = cur['lines_path'], cur['stores_path'].split(self.separator)
        used = set(work[(work['order_id'] == order_id) & (work['quantity'] > 0)]['path_id'])
        alts = []
        for pid in self.O2P_sol.get(order_id, []):
            if pid == path_id or pid in used:
                continue
            p = self.paths.loc[pid]
            if p['lines_path'] != lines_cur:
                continue
            st = p['stores_path'].split(self.separator)
            if len(st) != len(stores_cur):
                continue
            diff = [i for i in range(len(st)) if st[i] != stores_cur[i]]
            if diff == [phase + 1]:
                alts.append((pid, int(st[phase + 1])))
        return alts

    def exact_rate(q, cap, d_cur, s_cur):
        """Shortest duration d <= d_cur with q divisible by d and q/d <= cap (same quantity)."""
        for d in range(max(1, math.ceil(q / cap)), d_cur):
            if q % d == 0 and q // d <= cap:
                return d, q // d
        return d_cur, s_cur

    def try_improve(tid):
        t = work.loc[tid]
        if t['process'] == REM:
            return None
        order = self.og_orders.loc[t['order_id']]
        req, hi = int(order['request']), int(order['delivery']) - self.eps_h()
        line = self.lines.loc[int(t['node'].split('L')[1])]
        ph, path_id = int(t['phase_indx']), t['path_id']
        ch = chain(t['order_id'], path_id)
        pred, succ = ch.get(ph - 1), ch.get(ph + 1)
        q, old_end = int(t['quantity']), int(t['end'])
        d_cur, s_cur = int(t['duration']), int(t['speed'])
        in_s, out_s = _store_idx(t['in_store']), _store_idx(t['out_store'])

        configs = [(path_id, out_s)]
        if out_s is not None and succ is not None:
            configs += alternatives(t['order_id'], path_id, ph)

        for new_path, b_out in configs:
            if t['process'] == DEL:
                d, s = d_cur, s_cur
            else:
                cap = min(int(line['speed']), self.stores[in_s].max,
                          self.stores[b_out].max if b_out is not None else self.stores[in_s].max)
                d, s = exact_rate(q, cap, d_cur, s_cur) if s_cur <= cap else (d_cur, s_cur)
            lb = req
            if pred is not None:
                p = work.loc[pred]
                if self.blocking_tasks:
                    lb = max(lb, int(p['end']))
                elif s < int(p['speed']):
                    lb = max(lb, int(p['start']) + 1)
                else:
                    lb = max(lb, int(p['end']) + 1 - d)
            ub = hi - d
            if succ is not None:
                sc = work.loc[succ]
                if self.blocking_tasks:
                    ub = min(ub, int(sc['start']) - d)
                elif int(sc['speed']) < s:
                    ub = min(ub, int(sc['start']) - 1)
                else:
                    ub = min(ub, int(sc['end']) - 1 - d)
            ub = min(ub, old_end - d - 1)  # must finish strictly earlier
            if ub < lb:
                continue

            affected = {in_s, out_s, b_out}
            before = conflicts(affected)
            for st in range(lb, ub + 1):
                en = st + d
                if not machine_free(t['node'], st, en, tid):
                    continue
                saved = {c: work.at[tid, c] for c in ('start', 'end', 'duration', 'speed', 'out_store', 'path_id')}
                rewire = b_out != out_s
                if rewire:
                    saved_succ_in = work.at[succ, 'in_store']
                    chain_ids = list(ch.values())
                    rem_ids = list(work[(work['process'] == REM) & (work['order_id'] == t['order_id']) &
                                        (work['path_id'] == path_id)].index)
                    saved_paths = {c: work.at[c, 'path_id'] for c in chain_ids + rem_ids}
                    moved_rem = [r for r in rem_ids if _store_idx(work.at[r, 'in_store']) == out_s]
                    regs = (list(self.stores[out_s].in_tasks), list(self.stores[out_s].out_tasks),
                            list(self.stores[b_out].in_tasks), list(self.stores[b_out].out_tasks))
                work.at[tid, 'start'], work.at[tid, 'end'] = st, en
                work.at[tid, 'duration'], work.at[tid, 'speed'] = d, s
                if rewire:
                    work.at[tid, 'out_store'] = b_out
                    work.at[succ, 'in_store'] = b_out
                    for c in chain_ids + rem_ids:
                        work.at[c, 'path_id'] = new_path
                    for r in moved_rem:
                        work.at[r, 'in_store'] = b_out
                    leaving_out = set([succ] + moved_rem)
                    self.stores[out_s].in_tasks = [x for x in self.stores[out_s].in_tasks if x != tid]
                    self.stores[out_s].out_tasks = [x for x in self.stores[out_s].out_tasks if x not in leaving_out]
                    self.stores[b_out].in_tasks.append(tid)
                    self.stores[b_out].out_tasks.extend(sorted(leaving_out))
                if conflicts(affected) <= before:
                    return 'buffer' if rewire else 'move'
                # Revert.
                for c, v in saved.items():
                    work.at[tid, c] = v
                if rewire:
                    work.at[succ, 'in_store'] = saved_succ_in
                    for c, v in saved_paths.items():
                        work.at[c, 'path_id'] = v
                    for r in moved_rem:
                        work.at[r, 'in_store'] = out_s
                    (self.stores[out_s].in_tasks, self.stores[out_s].out_tasks,
                     self.stores[b_out].in_tasks, self.stores[b_out].out_tasks) = regs
        return None

    stats = collections.Counter()
    n_pass = 0
    for n_pass in range(max_passes):
        changed = False
        for tid in work[work['quantity'] > 0].sort_values(by=['start', 'phase_indx']).index.tolist():
            if time.time() - t0 > time_cap:
                break
            res = try_improve(tid)
            if res:
                stats[res] += 1
                changed = True
        if not changed or time.time() - t0 > time_cap:
            break

    # Validate the refined schedule on every buffer and machine; revert on any new problem.
    new_conflicts = _all_conflicts(self, work, initial) - conf_start
    overlaps = _overlaps(work)
    mk_after = _makespan(work, REM)
    ok = not new_conflicts and not overlaps and mk_after <= mk_before
    info = {'moves': stats['move'], 'buffer_changes': stats['buffer'], 'passes': n_pass + 1,
            'makespan_before': mk_before, 'makespan_after': mk_after, 'time_s': round(time.time() - t0, 2)}
    if not ok:
        self.warn(f"refinement reverted: new_conflicts={sorted(new_conflicts)[:10]} "
                  f"overlaps={dict(overlaps) if overlaps else {}} makespan {mk_before}->{mk_after}.")
        for s, (i, o) in zip(self.stores, original_regs):
            s.in_tasks, s.out_tasks = i, o
        self.live_fix_stats = dict(info, accepted=False)
        return original_tasks
    self.live_fix_stats = dict(info, accepted=True)
    aux.timed_print(f"Refinement: {stats['move']} moves, {stats['buffer']} buffer changes, "
                    f"makespan {mk_before}->{mk_after} slots in {time.time() - t0:.1f} s.")
    return work
