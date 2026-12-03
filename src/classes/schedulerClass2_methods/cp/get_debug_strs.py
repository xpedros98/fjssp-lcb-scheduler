from colorama import Fore, Style

def get_debug_strs(self):  # Get the strings of the activated debugging boolean variables (to disable unfeasible constraints).
    debug_strs = []
    for var in self.debug_bools:
        val = self.solver.Value(var)
        if not val:
            debug_strs.append(f"{var}")

    for var in self.debug_vars:
        val = self.solver.Value(var)
        if 'x' in str(var):
            debug_strs.append(f"{Fore.LIGHTCYAN_EX}{var} = {val}{Style.RESET_ALL}")
        else:
            debug_strs.append(f"{Fore.LIGHTGREEN_EX if val else Fore.LIGHTRED_EX}{var} = {val}{Style.RESET_ALL}")

    return debug_strs
