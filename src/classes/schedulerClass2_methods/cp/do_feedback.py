from ortools.sat.python import cp_model
from colorama import Fore, Style
from src import auxiliar as aux

def do_feedback(self, fb):  # Check the solver feedback and print some info accordingly.
    print()  # New line before feedback.
    self.optimal_reached = False
    if fb == cp_model.OPTIMAL:
        aux.timed_print(Fore.LIGHTGREEN_EX + 'Great, ¡OPTIMAL solution found!')
        self.optimal_reached = True
    elif fb == cp_model.FEASIBLE:
        aux.timed_print(Fore.CYAN + 'Ok, feasible solution found.')
    elif fb == cp_model.INFEASIBLE:
        aux.timed_print(Fore.LIGHTRED_EX + 'Bad news, the model is infeasible. _(¬.¬)_')
        fb = self.no_sol_str
    elif fb == cp_model.MODEL_INVALID:
        aux.timed_print(Fore.LIGHTRED_EX + "Model not valid. /(O.O`)\\")
        fb = self.no_sol_str
    else:
        aux.timed_print(Fore.LIGHTRED_EX + ': No solution found (UNKNOWN REASON). \\_(ºoº)_/')
        fb = self.no_sol_str
    print(Style.RESET_ALL, end='')
    
    # Get feedback about the model.
    try:
        validation = self.model.Validate()
        if validation:
            aux.timed_print(Fore.LIGHTYELLOW_EX + 'VALIDATION:\n' + validation + Style.RESET_ALL)
    except:
        pass


    return fb
