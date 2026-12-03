import math
import os
import numpy as np
import collections
import copy
import pandas as pd
import time
import csv
from colorama import Fore, Back, Style
import pygad
from src import auxiliar as aux

from src.classes.schedulerClass2_methods.validate.overlap_check import check_overlapping
from src.classes.schedulerClass2_methods.validate.first_available_line_start import first_available_line_start


def _passthrough(solution, values):
    return values


def _generation_record(ga):
    """Best individual of the last generation: fitness = -objective; feasible if objective < 1e9."""
    fit = max(ga.last_generation_fitness)
    return {'gen': int(ga.generations_completed), 'best_obj': float(-fit), 'feasible': bool(-fit < 10**9)}


def fix_schedule_ga(self):  # Genetic Algorithm fixing method.
    start = time.time()
    self.reset_tasks()

    # Decode against the post-split order set. jblsh/S-bounds reassigns self.og_orders to the
    # split orders, but self.curr_orders still holds the stale pre-split copy made at init (the
    # solve loop only refreshes it later, in loop_prev/QUICK-ALL). The genome was written from
    # the split set, so we must align curr_orders to og_orders here or order-ids won't be found.
    self.curr_orders = self.og_orders.copy()

    # Population: a single CSV, or a folder with one genome file per Foundational run (read in name order).
    initial_pop_path = self.initial_pop_path
    files = ([initial_pop_path] if os.path.isfile(initial_pop_path) else
             [os.path.join(initial_pop_path, f) for f in sorted(os.listdir(initial_pop_path)) if f.endswith('.csv')])
    rows = [list(map(int, row)) for fp in files for row in csv.reader(open(fp, 'r')) if row]
    initial_pop = np.array(rows)
    print(initial_pop.shape)
    # Diversity of the population: distinct genomes and distinct routings (path genes only).
    self.ga_pop_stats = {'n': len(rows), 'distinct_genomes': len({tuple(r) for r in rows})}

    self.orders_ref = []
    domains = []
    gene_dependences = []
    final_pop = []
    # Quantity of every phase of every order (= order quantity). Durations and speeds are NOT taken from
    # the genome file: they follow the line the path assigns to each phase (see _dur_speed below).
    self._order_phase_q = collections.defaultdict(list)
    self.warn('Quantity ascending TRUE or FALSE?')

    # Helpers for guided operators (populated from the first genome row only).
    self._path_gene_indices = set()      # gene indices that encode a path_id
    self._gene_to_order = {}             # path-gene index -> order_id
    self._order_slices = []              # list of (lo, hi) gene-index ranges, one per order
    self._order_path_gi = {}             # order_id -> gene index of its path_id gene
    self._order_n_phases = {}            # order_id -> number of phases for its product
    self._order_phase_bounds = {}        # order_id -> list of (lo, hi) start-time windows, one per phase
    # path_id -> list of line / store indices (one per phase / per phase boundary). Cached so the
    # mutation hot path doesn't re-parse the separator-joined strings on every candidate evaluation.
    self._path_lines_cache = {}
    self._path_stores_cache = {}
    for pid in self.paths.index:
        self._path_lines_cache[int(pid)] = [int(j) for j in self.paths.loc[pid]['lines_path'].split(self.separator)]
        self._path_stores_cache[int(pid)] = [int(j) for j in self.paths.loc[pid]['stores_path'].split(self.separator)]

    # (order, phase, path) -> (duration, speed). Minimal-time and quantity-consistent on the line the
    # path assigns to the phase: the speed is bounded by the line speed and by the capacity of the input
    # and output buffers, as in the Foundational model (add_tasks_constraints), the duration is the
    # smallest one that moves the phase quantity, and the speed is then lowered to the smallest one that
    # still moves it in that duration (speed x duration >= quantity, as in the CP model).
    self._ds_cache = {}

    def _dur_speed(oid, ph, pid):
        key = (oid, ph, pid)
        if key not in self._ds_cache:
            q = self._order_phase_q[oid][ph]
            line = self._path_lines_cache[pid][ph]
            stores = self._path_stores_cache[pid]
            cap = min(int(self.lines.loc[line]['speed']), int(self.stores[stores[ph]].max),
                      int(self.stores[stores[ph + 1]].max) if ph + 1 < len(stores) else q)
            d = max(1, math.ceil(q / max(1, cap)))
            self._ds_cache[key] = (d, math.ceil(q / d))
        return self._ds_cache[key]
    self._dur_speed = _dur_speed  # also used by Scheduler.fitness_func

    def _phase_lb(lo, prev_start, prev_dur, prev_speed, speed, dur):
        """Earliest legal start of a phase given the previous phase placement (mirrors the
        precedence rule used by the validated `cpf` heuristic) and the phase's own window `lo`."""
        if prev_start is None:
            return lo
        if speed < prev_speed:
            return max(lo, prev_start + 1)
        return max(lo, prev_start + prev_dur + 1 - dur)

    def _make_dep(path_gi, ph):
        """gene_constraint of the start gene of phase `ph` (built-in PyGAD mode): start values allowed
        after the previous phase, with durations and speeds of the path currently in the genome.
        PyGAD requires exactly 2 positional args, so the indices are bound by this factory."""
        def dep(solution, values):
            pid = int(solution[path_gi])
            if pid not in self._path_lines_cache:
                return values
            prev_d, prev_s = _dur_speed(oid_of_path_gi[path_gi], ph - 1, pid)
            d, s = _dur_speed(oid_of_path_gi[path_gi], ph, pid)
            lb = _phase_lb(-10**12, int(solution[path_gi + ph]), prev_d, prev_s, s, d)
            return [val for val in values if lb <= val]
        return dep
    oid_of_path_gi = {}

    for i in range(initial_pop.shape[0]):
        og_genome = initial_pop[i]
        curr_orders = []
        genome = []
        cnt = 0
        genome_indx = 0
        # Decode by following the order-ids embedded in the genome itself, not by re-deriving
        # the order via sort_values. This decouples the decode from sort stability and from the
        # ascending flag: equal-quantity ties no longer have to come out in the exact order they
        # did at CP write time (the cause of the "orders ids problems" mismatch).
        while cnt < len(og_genome):
            order_id = int(og_genome[cnt])
            if order_id not in self.curr_orders.index:
                self.problem_found(f"fix GA: order {order_id} from genome not in curr_orders.")
            order = self.curr_orders.loc[order_id]
            product = order['product']
            if not i:
                self.orders_ref.append(order_id)
            else:
                curr_orders.append(order_id)
            cnt += 1

            order_lo = genome_indx  # start of this order's gene slice

            # path_id gene
            genome.append(og_genome[cnt])
            if not i:
                product_paths = [int(p) for p in self.paths[self.paths['product'] == product].index]
                domains.append(product_paths)
                gene_dependences.append(_passthrough)
                self._path_gene_indices.add(genome_indx)
                self._gene_to_order[genome_indx] = order_id
                self._order_path_gi[order_id] = genome_indx
                self._order_phase_bounds[order_id] = []
                oid_of_path_gi[genome_indx] = order_id
                path_gi = genome_indx
            cnt += 1
            genome_indx += 1

            for phase_indx, phase in enumerate(aux.get_phases(self.formulas[product])):
                # task start gene
                genome.append(og_genome[cnt])
                cnt += 1
                genome_indx += 1

                # task duration and speed of the file (not genes) are skipped: every phase moves the
                # order quantity, and the GA derives duration and speed from the line of each path.
                if not i:
                    self._order_phase_q[order_id].append(int(math.ceil(order['quantity'])))
                    # Window valid for every admissible path: latest start with the longest duration.
                    d_max = max(_dur_speed(order_id, phase_indx, p)[0] for p in product_paths)
                    start_lb = int(order['request'])
                    start_ub = int(order['delivery'] - d_max)
                    if start_ub <= start_lb:
                        self.problem_found(f"Order {order_id} phase {phase_indx}: window too tight for duration {d_max}.")
                        start_ub = start_lb + 1
                    domains.append(list(range(start_lb, start_ub)))
                    # (lo, hi) inclusive window used by mutation/repair to clamp start times.
                    self._order_phase_bounds[order_id].append((start_lb, start_ub - 1))
                    gene_dependences.append(_make_dep(path_gi, phase_indx) if phase_indx else _passthrough)
                cnt += 2

            if not i:
                self._order_slices.append((order_lo, genome_indx))
                self._order_n_phases[order_id] = genome_indx - order_lo - 1  # all genes in this slice except the path gene

        if i and str(curr_orders) != str(self.orders_ref):
            self.problem_found(f"fix GA: orders ids problems 2.")

        final_pop.append(genome)

    self.O2tasks = collections.defaultdict(list)

    final_pop = np.array(final_pop)
    path_cols = sorted(self._path_gene_indices)
    self.ga_pop_stats['distinct_routings'] = len({tuple(r[path_cols]) for r in final_pop})
    self.warn(f"GA population: {self.ga_pop_stats['n']} genomes, {self.ga_pop_stats['distinct_genomes']} distinct, "
              f"{self.ga_pop_stats['distinct_routings']} distinct routings.")
    assert len(domains) == final_pop.shape[1], (
        f"genome shape mismatch: {len(domains)} domains vs {final_pop.shape[1]} genes")

    # Per-path conflict bookkeeping for guided mutation.
    # _path_score[order_id][path_id] = [n_evals, sum_total_penalty]
    self._path_score = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))

    # --- Helpers shared by the mutation operator ---------------------------------------------
    def _clamp_order_starts(sol):
        """Force every order's start genes back inside their [lo, hi] window AND into a valid
        phase ordering. Cheap safety net applied after every move so the genome stays legal."""
        for oid in self.orders_ref:
            path_gi = self._order_path_gi[oid]
            pid = int(sol[path_gi])
            bounds = self._order_phase_bounds[oid]
            prev_start = prev_dur = prev_speed = None
            for ph in range(self._order_n_phases[oid]):
                lo, hi = bounds[ph]
                dur, speed = _dur_speed(oid, ph, pid)
                lb = _phase_lb(lo, prev_start, prev_dur, prev_speed, speed, dur)
                gi = path_gi + 1 + ph
                sol[gi] = int(min(max(int(sol[gi]), lb), max(lb, hi)))
                prev_start, prev_dur, prev_speed = int(sol[gi]), dur, speed

    def _others_by_line(sol, exclude_oid):
        """{line -> [(start, end), ...]} of every order's tasks EXCEPT `exclude_oid`."""
        by_line = collections.defaultdict(list)
        for oid in self.orders_ref:
            if oid == exclude_oid:
                continue
            path_gi = self._order_path_gi[oid]
            pid = int(sol[path_gi])
            lines = self._path_lines_cache.get(pid)
            n_ph = self._order_n_phases[oid]
            if lines is None or len(lines) < n_ph:
                continue
            for ph in range(n_ph):
                s = int(sol[path_gi + 1 + ph])
                by_line[lines[ph]].append((s, s + _dur_speed(oid, ph, pid)[0]))
        return by_line

    def _left_shift_order(sol, oid, others_by_line, keep_start=False):
        """Place `oid`'s phases at the earliest line-feasible start (>= precedence/window lower
        bound) given the other orders' fixed intervals. Resolves line overlaps.
        keep_start=False: compaction from the window opening (trims makespan; re-fits timing after a
        path change). keep_start=True: repair only, each phase starts no earlier than its current
        gene, so a delay chosen by the mutation is kept and the phase is pushed right only as far as
        the first overlap-free slot."""
        path_gi = self._order_path_gi[oid]
        pid = int(sol[path_gi])
        lines = self._path_lines_cache.get(pid)
        n_ph = self._order_n_phases[oid]
        if lines is None or len(lines) < n_ph:
            return
        bounds = self._order_phase_bounds[oid]
        # local copy so phases of the same order placed on a shared line don't overlap each other
        occupied = collections.defaultdict(list, {ln: list(iv) for ln, iv in others_by_line.items()})
        prev_start = prev_dur = prev_speed = None
        for ph in range(n_ph):
            lo, hi = bounds[ph]
            dur, speed = _dur_speed(oid, ph, pid)
            lb = _phase_lb(lo, prev_start, prev_dur, prev_speed, speed, dur)
            if keep_start:
                lb = max(lb, int(sol[path_gi + 1 + ph]))
            line = lines[ph]
            place = first_available_line_start(self, lb, sorted(occupied[line]), dur)
            sol[path_gi + 1 + ph] = place
            occupied[line].append((place, place + dur))
            prev_start, prev_dur, prev_speed = place, dur, speed

    def _block_shift_order(sol, oid, delta):
        """Slide the whole order earlier/later by `delta` ticks (keeps internal precedence)."""
        path_gi = self._order_path_gi[oid]
        for ph in range(self._order_n_phases[oid]):
            gi = path_gi + 1 + ph
            sol[gi] = int(sol[gi]) + delta

    def _jitter_order(sol, oid):
        """Small independent random nudge per phase (local timing exploration)."""
        path_gi = self._order_path_gi[oid]
        bounds = self._order_phase_bounds[oid]
        for ph in range(self._order_n_phases[oid]):
            lo, hi = bounds[ph]
            span = max(1, (hi - lo) // 10)
            gi = path_gi + 1 + ph
            sol[gi] = int(sol[gi]) + int(np.random.randint(-span, span + 1))

    # --- Mutation operator: searches BOTH paths and start times. -----------------------------
    #   For ~20% of orders per child: maybe reassign the path (history-weighted), then apply a
    #   timing move. If the path changed, the timing is re-fitted to the new lines via left-shift
    #   (the path<->timing coupling that was missing before). A final clamp keeps every genome
    #   inside its windows and phase ordering. Note: O(n_mut * n_orders) per child from rebuilding
    #   the other-orders line map; fine for demo sizes, revisit for very large real cases.
    def _mutation(offspring, ga_instance):
        n_orders = len(self.orders_ref)
        n_mut_orders = max(1, int(round(n_orders * 0.20)))
        gene_space = ga_instance.gene_space
        for i in range(offspring.shape[0]):
            sol = offspring[i]
            for oi in np.random.choice(n_orders, n_mut_orders, replace=False):
                oid = self.orders_ref[oi]
                path_gi = self._order_path_gi[oid]

                # --- PATH MOVE (history-weighted): explore which lines/buffers the order uses.
                path_changed = False
                if np.random.rand() < 0.5:
                    cands = gene_space[path_gi]
                    if cands:
                        scores = self._path_score[oid]
                        w = np.empty(len(cands), dtype=float)
                        for k, p in enumerate(cands):
                            n_evals, sum_pen = scores[p]
                            avg = (sum_pen / n_evals) if n_evals else 0.0
                            w[k] = 1.0 / (1.0 + avg)
                        sol[path_gi] = int(np.random.choice(cands, p=w / w.sum()))
                        path_changed = True

                # --- TIME MOVE: refit after a path change, else pick an exploration move.
                others = _others_by_line(sol, oid)
                if path_changed or np.random.rand() < 0.8:
                    move = 'compact' if path_changed else np.random.choice(['block', 'jitter', 'compact'])
                    if move == 'block':
                        lo, hi = self._order_phase_bounds[oid][0]
                        span = max(1, (hi - lo) // 4)
                        _block_shift_order(sol, oid, int(np.random.randint(-span, span + 1)))
                    elif move == 'jitter':
                        _jitter_order(sol, oid)
                    else:
                        _left_shift_order(sol, oid, others)
                # --- REPAIR (every mutated order): back into windows and phase order, then each phase
                # to the first overlap-free slot at or after its current start (delays are kept).
                _clamp_order_starts(sol)
                _left_shift_order(sol, oid, others, keep_start=True)
            _clamp_order_starts(sol)
        return offspring

    # --- Per-order block crossover: each child inherits whole-order plans from one parent. ---
    def _block_crossover(parents, offspring_size, ga_instance):
        offspring = np.empty(offspring_size, dtype=int)
        n_parents = parents.shape[0]
        n_slices = len(self._order_slices)
        for k in range(offspring_size[0]):
            p1 = parents[k % n_parents]
            p2 = parents[(k + 1) % n_parents]
            child = p1.copy()
            mask = np.random.rand(n_slices) < 0.5
            for take_p2, (lo, hi) in zip(mask, self._order_slices):
                if take_p2:
                    child[lo:hi] = p2[lo:hi]
            offspring[k] = child
        return offspring

    ga_kwargs = dict(
        gene_type=int,
        num_generations=self.ga_generations,
        num_parents_mating=int(final_pop.shape[0] / 3),
        fitness_func=self.fitness_func,
        # Population size = number of rows of initial_population (PyGAD takes it from there; a
        # sol_per_pop argument is ignored when a population is supplied). Each generation: the
        # keep_elitism best are copied, the rest are offspring of num_parents_mating parents.
        num_genes=final_pop.shape[1],
        gene_space=domains,
        initial_population=final_pop,
        parent_selection_type="tournament",
        mutation_percent_genes=20,
        keep_elitism=max(2, int(final_pop.shape[0] * 0.1)),
        suppress_warnings=True,
        keep_parents=0,
        random_seed=getattr(self, 'ga_seed', 4),
        on_generation=lambda ga: self.ga_history.append(_generation_record(ga)),
    )
    self.ga_history = []  # per generation: best objective and whether it is buffer-feasible
    if self.ga_builtin:
        self.warn("GA mode: PURE PyGAD (two-point crossover + random mutation + gene_constraint).")
        ga_kwargs.update(
            crossover_type="two_points",
            mutation_type="random",
            gene_constraint=gene_dependences,
        )
    elif self.ga_ablation:
        self.warn("GA mode: ABLATION (guided operators + repair, NO selection/crossover/elitism).")
        ga_kwargs.update(
            crossover_type=None,             # offspring = selected parents (no recombination)
            mutation_type=_mutation,         # same guided path+timing operators + repair
            parent_selection_type="random",  # remove selection pressure
            keep_elitism=0,                  # remove elitism
        )
    else:
        self.warn("GA mode: GUIDED custom operators (path + timing moves).")
        ga_kwargs.update(
            crossover_type=_block_crossover,
            mutation_type=_mutation,
        )
    self.ga_model = pygad.GA(**ga_kwargs)
    self.last_completed_gen = 0

    self.ga_model.run()
    solution, final_obj, _ = self.ga_model.best_solution()
    fitness_val = -final_obj
    if fitness_val < 10**9:
        print(f"Best feasible makespan: {int(fitness_val)}")
    else:
        print(f"Best solution is INFEASIBLE (raw fitness magnitude: {int(fitness_val)})")
    print("Genome:", solution)

    # Decode only the best solution into self.tasks / self.nov / self.stores.
    # (fitness_func appends feasible individuals to self.GA_sols during evolution for logging.)
    cnt = 0
    for order_id in self.orders_ref:
        order = self.og_orders.loc[order_id]
        product = order['product']

        path_id = int(solution[cnt])
        cnt += 1

        path_row = self.paths.loc[path_id]
        lines_path = [int(j) for j in path_row['lines_path'].split(self.separator)]
        stores_path = [int(j) for j in path_row['stores_path'].split(self.separator)]
        for phase_indx, phase in enumerate(aux.get_phases(self.formulas[product])):
            task_id = self.tasks.shape[0]

            if phase_indx and solution[cnt] < solution[cnt - 1]:
                self.problem_found(f"Fix GA: end < start !?")

            dur, speed = _dur_speed(order_id, phase_indx, path_id)
            line_indx = lines_path[phase_indx]
            self.nov[line_indx].append((int(solution[cnt]), int(solution[cnt] + dur)))

            in_store_indx = stores_path[phase_indx]
            out_store_indx = stores_path[phase_indx + 1] if phase_indx + 1 < len(stores_path) else None

            in_store = self.stores[in_store_indx]
            in_store.out_tasks.append(task_id)
            if out_store_indx is not None:
                out_store = self.stores[out_store_indx]
                out_store.in_tasks.append(task_id)

            new_task = pd.DataFrame({'node': f"L{line_indx}",
                                    'og_line': None,
                                    'process': phase[0],
                                    'order_id': order_id,
                                    'product': product,
                                    'path_id': path_id,
                                    'phase_indx': phase_indx,
                                    'start': int(solution[cnt]),
                                    'end': int(solution[cnt] + dur),
                                    'duration': dur,
                                    'speed': speed,
                                    'quantity': int(speed * dur),
                                    'in_store': in_store_indx,
                                    'out_store': out_store_indx,
                                    'bool': None,
                                    'int': None}, index=[task_id])
            self.tasks = pd.concat([self.tasks, new_task])

            cnt += 1

    nov_fb = check_overlapping(self.nov)
    if len(nov_fb.keys()):
        print(aux.highlight(nov_fb))

    if len(self.tasks.index):
        makespan_start = min(self.tasks['start'])
        makespan_end = max(self.tasks['end'])
        self.makespan = makespan_end - makespan_start

        if self.timespan < makespan_end:
            self.warn(f"fix is returning a solution longer than the latest delivery date ({self.timespan} < {self.makespan}).")

        if len(self.tasks['order_id'].unique()) < len(self.curr_orders.index):
            self.warn('fix fails when ordered quantities are greater than the stores. May it be the case?')

        self.terms[0] = self.makespan
        self.terms[1] = self.total_cost
        self.terms[2] = self.start_del_diffs

        from src.classes.schedulerClass2_methods.cp.buffer_dynamics import weighted_objective
        self.full_objective = weighted_objective(self)

        self.last_sols_num = 1
        self.increase_pop(f"GA", [], f" FEAS {len(self.tasks['order_id'].unique())}/{len(self.curr_orders.index)}", 0, time.time() - start)
    else:
        self.increase_pop(f"GA", [], self.no_sol_str, 0, time.time() - start)
