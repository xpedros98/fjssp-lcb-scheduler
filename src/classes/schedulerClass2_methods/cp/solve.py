from colorama import Fore, Style, Back
from ortools.sat.python import cp_model
from ortools.sat.python import cp_model
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.validate.fix_schedule_quick import fix_schedule_quick
from src.classes.schedulerClass2_methods.cp.get_debug_strs import get_debug_strs
from src.classes.schedulerClass2_methods.cp.do_feedback import do_feedback

def solve(self, modelling_time):  # Solve the model.
    # Creates the solver.
    self.solver = cp_model.CpSolver()
    self.solver.parameters.num_search_workers = self.workers_num
    self.solver.parameters.enumerate_all_solutions = self.multiple_solutions
    # self.solver.parameters.relative_gap_limit = 10  # (best - min_bound)/min_bound · 100 [%] by which the solver is interrupted.
    # self.solver.parameters.fill_tightened_domains_in_response = True
    self.solver.parameters.stop_after_first_solution = self.first_sol_flag
    self.solver.parameters.log_search_progress = self.solver_fb
    self.solver.parameters.log_to_stdout = self.solver_fb
    if getattr(self, 'random_seed', None) is not None:
        self.solver.parameters.random_seed = int(self.random_seed)
    # self.solver.parameters.cp_model_presolve = False
    # self.solver.parameters.search_branching = cp_model.HINTS
    # Set a timeout for the solver, or warns if deactivated.
    if 0 < self.solver_timeout_s:
        self.solver.parameters.max_time_in_seconds = int(self.solver_timeout_s)
        print(Fore.LIGHTYELLOW_EX + f" Timeout: {aux.time_corrector(self.solver_timeout_s)}" + Style.RESET_ALL, end='' if self.debugging_flag else '\n')
    else:
        print(Fore.YELLOW + ' WARNING: timeout deactivated!' + Style.RESET_ALL, end='' if self.debugging_flag else '\n')
    if self.debugging_flag: print(Fore.YELLOW + f" {Back.LIGHTRED_EX}{Fore.BLUE}[DEBUGGING]{Style.RESET_ALL}" + Style.RESET_ALL)

    # Initialize the variables for the next solution set.
    self.solution_printer = aux.MultipleSolutionManager(self)

    # proto = self.model.Proto()
    # self.warn("compara els txt de les proto amb una ia, han de ser iguals!")
    # with open(f"proto_info_{self.optimizations_cnt}.txt", "w", encoding="utf-8") as f:
    #     f.write(f"vars {proto.variables}\n")
    #     f.write(f"constraints {proto.constraints}\n")
    #     f.write(f"obj_terms {proto.objective.vars}\n")

    # Solve the model and do feedback.
    # print(aux.highlight(f"{self.blankspaces} -> Memory usage: {psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2:.2f} MB"))
    if self.multiple_solutions:
        self.solution_printer = aux.MultipleSolutionManager(self)
        feedback = self.solver.Solve(self.model, self.solution_printer)
    else:
        feedback = self.solver.Solve(self.model)
    feedback = do_feedback(self, feedback)
    # print(aux.highlight(f"{self.blankspaces} -> Memory usage: {psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2:.2f} MB"))

    if feedback == self.no_sol_str:
        pass

    # Get feedback about the model.
    validation = self.model.Validate()
    if validation:
        aux.timed_print(Fore.LIGHTYELLOW_EX + 'VALIDATION:\n' + validation + Style.RESET_ALL)

    # Do feedback if the solution is feasible.
    if feedback in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        self.last_sols_num = 1
        self.increase_pop(self.solver, get_debug_strs(self), feedback, modelling_time, self.solver.WallTime())

        if self.fix_schedule_quick_flag and not self.modelling_case and self.automatic_mode != 3 and len(self.report['conflicts']) and not self.multiple_solutions:
            self.warn('ok conflicts detected.')
            fix_schedule_quick(self, self.report, self.pop['tasks'][-1])
    else:
        if self.reduce_domains_flag: self.save_domains()
        self.increase_pop(self.solver, [], self.no_sol_str, modelling_time, self.solver.WallTime())
