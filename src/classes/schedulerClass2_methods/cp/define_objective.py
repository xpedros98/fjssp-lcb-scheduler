import math
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.buffer_dynamics import TERM_INDEX, N_TERMS

# Admitted maximum relative error of the criterion (thesis: e_max). Every active integer weight
# is scaled to at least 1 / E_MAX = 10^4, so its relative rounding error is at most E_MAX / 2
# (0.005 %) and the optimum of the integer objective is within E_MAX * sum(w) of the real one.
E_MAX = 1e-4
# Keep the largest possible objective value well inside the solver's 64-bit range.
MAX_OBJECTIVE = 2 ** 60


def define_objective(self):  # Define the normalized, weighted objective.
    """Objective  F = sum_z w_z * f_z / f_z^max  (each term normalized by its own valid bound).

    CP-SAT needs integer coefficients, so F is multiplied by a data-dependent scale C (thesis: eta)
    and each normalized weight is rounded to an integer weight (thesis: tilde w_z):
    coef_z = round(C * w_z / f_z^max). Multiplying by C does not change the optimal schedule; C is
    chosen from the instance so that every active integer weight is >= 1 / E_MAX, which bounds the
    relative rounding error of each one by E_MAX / 2.
    """
    # Valid upper bounds of the six terms, accumulated during model build.
    fresh_bound = self.max_freshness_sum or int(sum(self.curr_orders['delivery']))
    qty_bound = self.max_quantity_sum or sum(self.curr_orders['quantity'])
    raw = [self.makespan, self.total_cost, self.start_del_diffs,
           self.active_tasks_sum, self.active_starts_sum, self.quantity_sum]
    f_max = [max(1, int(self.timespan)), max(1, int(self.max_total_cost)), max(1, int(fresh_bound)),
             max(1, len(self.tasks)), max(1, int(self.max_starts_sum)), max(1, int(qty_bound))]

    # Weights per term (bound by name).
    w = [0.0] * N_TERMS
    for name, value in self.weights.items():
        if name not in TERM_INDEX:
            self.problem_found(f"objective: unknown weight key '{name}' (valid: {sorted(TERM_INDEX)})")
            continue
        w[TERM_INDEX[name]] += float(value)
    active = [z for z in range(N_TERMS) if w[z] > 0]
    if not active:
        self.problem_found("objective: all weights are zero.")
        return

    # Data-dependent scale: smallest active integer weight C * w_z / f_z^max >= 1 / E_MAX.
    inv_e = round(1 / E_MAX)  # 10^4, kept as an exact integer so the scale is computed exactly
    worst_ratio = max(f_max[z] / w[z] for z in active)
    C = 10 ** math.ceil(math.log10(inv_e * worst_ratio))
    while C * sum(w[z] for z in active) > MAX_OBJECTIVE and inv_e > 10:  # overflow guard: e_max x 10
        inv_e //= 10
        C = 10 ** math.ceil(math.log10(inv_e * worst_ratio))
        self.warn(f"objective: scale reduced to keep the objective in range (e_max {1 / inv_e:g}).")
    coef = [int(round(C * w[z] / f_max[z])) if w[z] > 0 else 0 for z in range(N_TERMS)]

    # Raw (unscaled) term values are kept for reporting.
    self.terms = list(raw)
    self.makespan_norm = 1
    self.norm_factor = C
    self.max_q_sum_obj = qty_bound
    self.max_freshness_obj = fresh_bound * self.Ts  # legacy field kept in seconds
    names = ['makespan', 'cost', 'freshness', 'lines', 'starts', 'quantity']
    self.objective_scaling = {
        'C': C,
        'terms': {names[z]: {'w': w[z], 'f_max': f_max[z], 'coef': coef[z],
                             'max_rel_rounding_error': (0.5 / coef[z]) if coef[z] else None}
                  for z in range(N_TERMS)},
    }
    self.warn("objective scaling: C=%.0e | " % C + "  ".join(
        f"{names[z]}: w={w[z]:g} f_max={f_max[z]} coef={coef[z]}" for z in active))

    self.full_objective = sum(coef[z] * raw[z] for z in active)
    if self.debugging_flag:
        self.model.Minimize(self.full_objective - sum(self.debug_bools))
    else:
        self.model.Minimize(self.full_objective)

    aux.timed_print('Objective defined.')
