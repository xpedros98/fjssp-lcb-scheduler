import matplotlib.pyplot as plt
import networkx as nx
from colorama import Fore, Style
import time
import datetime
import os
import pickle
import json
from statistics import mean
from IPython.display import display
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.plot.get_sys_graph import get_sys_graph
from src.classes.schedulerClass2_methods.plot.show_sol import show_sol

def print_quest(self):  # Manage an interactive thread to check the solutions.
    print_options(self)
    input_quest = "\n" + Fore.LIGHTBLUE_EX + self.blankspaces + "¿Solution to display?: " + Style.RESET_ALL

    inputted = read_input(self, input(input_quest))

    while -1 <= inputted:
        # Plot the current solution.
        if 0 <= inputted < len(self.pop['tasks']):
            show_sol(self, inputted)
            aux.timed_print(Fore.CYAN + 'OK: Solution %i from the database already shown.' % (inputted))
        elif inputted == -1:
            pass
        else:
            aux.timed_print(
                Fore.RED + 'ERROR: inputted index is out of range [0, %i).' % (len(self.pop['tasks'])))

        # Ask for more plots.
        inputted = read_input(self, input(input_quest))

    aux.timed_print(Fore.CYAN + 'Skipped.' + Style.RESET_ALL)
    print(Style.RESET_ALL, end='')

def print_options(self):
    aux.timed_print(Fore.CYAN + \
                    f" ------------------------ OPTIONS ------------------------\n" + self.blankspaces + \
                    f"| Number: show the corresponding index solution.        |\n" + self.blankspaces + \
                    f"| 'G': show factory's graph.                            |\n" + self.blankspaces + \
                    f"| 'S': show schedules comparison.                       |\n" + self.blankspaces + \
                    f"| '{Fore.GREEN if self.all_stores_monitoring else Fore.RED}A{Fore.CYAN}': toggle all stores monitoring flag.               |\n" + self.blankspaces + \
                    f"| '{Fore.GREEN if self.show_speeds_n_processes else Fore.RED}P{Fore.CYAN}': toggle tasks labels.                             |\n" + self.blankspaces + \
                    f"| 'T': print tasks.                                     |\n" + self.blankspaces + \
                    f"| 'H': print options.                                   |\n" + self.blankspaces + \
                    f"| 'X': skip.                                            |\n" + self.blankspaces + \
                    f"| 'K': show actual shop state for a specific k.         |\n" + self.blankspaces + \
                    f"| 'C': constraints debugger.                            |\n" + self.blankspaces + \
                    f"| 'V': variables debugger.                              |\n" + self.blankspaces + \
                    f"| Enter: proceed.                                       |\n" + self.blankspaces + \
                    f"---------------------------------------------------------\n", '')

def read_input(self, inputted):
    if inputted in ['a', 'A']:
        self.all_stores_monitoring = not self.all_stores_monitoring
        print_options(self)
    elif inputted in ['p', 'P']:
        self.show_speeds_n_processes = not self.show_speeds_n_processes
        return self.showing_index
    elif inputted in ['t', 'T']:
        print(f"taskss:\n{self.pop['tasks'][self.showing_index]}")
    elif inputted in ['h', 'H']:
        print_options(self)
    elif 'k' in inputted:
        k = int(inputted.split('k')[1])
        if 0 <= k < self.timespan:
            get_sys_graph(self, k)
        plt.show()
        plt.close()
    elif 'c' in inputted:
        print(self.pop['model'][self.showing_index if self.showing_index < len(self.pop['model']) else -1].constraints[int(inputted.split('c')[1])])
    elif 'v' in inputted:
        print(self.pop['model'][self.showing_index if self.showing_index < len(self.pop['model']) else -1].variables[int(inputted.split('v')[1])])
    else:
        try:
            return int(inputted)
        except ValueError:
            return -2
    return -1

def print_problems(self):  # Print on execution errors.
    # if len(self.quick_indexes):
    #     for p in self.L2S_paths.keys():
    #         print(Fore.CYAN + f"{p}: {self.L2S_paths[p]}")
    #     print()
    #     for order_id in self.O2schedule:
    #         print(aux.highlight(f"{order_id}: {self.O2schedule[order_id]}"))
    if len(self.problems):
        print(Fore.LIGHTRED_EX + "\n · Problems summary ·")
        for problem in self.problems:
            print(problem)
        print(Style.RESET_ALL, end='')

def final_print(self):  # Do ending feedback.
    aux.timed_print(Fore.LIGHTMAGENTA_EX + '· Original orders groups summary ·')
    # Escrivim el datagrid a la terminal.
    display(self.og_orders)

    # Print time report.
    absolute_final = (time.time() - self.absolute_start)
    if len(self.groups_times):
        print(Fore.LIGHTYELLOW_EX + '\n' + self.blankspaces + '· Time Report ·')
        mean_time = mean(self.groups_times)
        print(f"· Orders group minimum runtime: {aux.time_corrector(min(self.groups_times))}")
        print(
            f"· Orders group mean runtime:    {aux.time_corrector(mean_time)} ({round(100 * mean_time / absolute_final, 2)} %)")
        print(f"· Orders group maximum runtime: {aux.time_corrector(max(self.groups_times))}")

    print(f"{Fore.LIGHTYELLOW_EX}\n{self.blankspaces}· Total runtime: {aux.highlight(aux.time_corrector(absolute_final))}")

    print_problems(self)

    aux.timed_print(f"{Fore.LIGHTGREEN_EX}{len(self.pop['tasks'])}{Style.RESET_ALL} solutions obtained from: {Fore.MAGENTA}{self.order_name}{Style.RESET_ALL} and {Fore.MAGENTA}{self.fac_name}{Style.RESET_ALL}")

    if len(self.groups_db):
        print(Fore.BLUE + '\n' + self.blankspaces + '\n · Equivalent orders groups summary ·')
        display(self.groups_db)

    if len(self.sols_db):
        print(Fore.LIGHTBLUE_EX + '\n' + self.blankspaces + '\n · Solutions summary ·')
        display(self.sols_db)
    
    display(self.pop['tasks'][-1])
    if len(self.pop['tasks']) and self.final_print_flag:  # It should be greater than 1 because the first one is a hint.
        print_quest(self)
    else:
        aux.timed_print(Fore.YELLOW + 'Try again, ' + Fore.RED + 'fail again, ' + Fore.GREEN + 'fail better!' + Style.RESET_ALL)

def save_output(self):
    solved_tasks = self.pop['tasks'][-1]
    out_json = []
    for order_id, order in self.og_orders.sort_values(by=['OGid'], ascending=[True]).iterrows():
        tasks = []
        for task_id, task in solved_tasks[solved_tasks['order_id'] == order_id].iterrows():
            if task['duration'] and task['quantity']:
                tasks.append({"name": self.lines.loc[int(task['node'].split('L')[1])]['name'],
                                "linia": self.lines.loc[int(task['node'].split('L')[1])]['name'],
                                "formula_step": int(task['phase_indx']),
                                "process": self.lines.loc[int(task['node'].split('L')[1])]['process'],
                                "start": datetime.datetime.fromtimestamp(self.request_0 + task['start']*self.Ts).strftime('%Y-%m-%dT%H:%M:%S'),
                                "end": datetime.datetime.fromtimestamp(self.request_0 + task['end']*self.Ts).strftime('%Y-%m-%dT%H:%M:%S'),
                                "FechaInicioLote": datetime.datetime.fromtimestamp(self.request_0 + task['start']*self.Ts).strftime('%Y-%m-%dT%H:%M:%S'),
                                "FechaFinLote": datetime.datetime.fromtimestamp(self.request_0 + task['end']*self.Ts).strftime('%Y-%m-%dT%H:%M:%S'),
                                "duration_s": int(task['duration']*self.Ts),
                                "duration_str": aux.time_corrector(task['duration']*self.Ts),
                                "speed": int(task['speed']/self.Ts),
                                "quantity": int(task['quantity']),
                                "entrada": int(self.stores[task['in_store']].name.split('_')[2]) if len(self.stores[task['in_store']].name.split('_')) > 2 else int(self.stores[task['in_store']].name.split('_')[0]),
                                "sortida": (int(self.stores[task['out_store']].name.split('_')[2]) if len(self.stores[task['out_store']].name.split('_')) > 2 else int(self.stores[task['out_store']].name.split('_')[0])) if task['out_store'] else '',
                                "in_store_name": self.stores[task['in_store']].name,
                                "out_store_name": self.stores[task['out_store']].name if task['out_store'] else ''})
            elif task['duration'] or task['quantity']:
                self.warn(f"pop: smthng incoherent with tasks?\n{task}")
        
        out_json.append({"order_id": int(order['OGid']) if order['OGid'] is not None else "null",
                        "xPlanificacion_id": int(order['OGid']) if order['OGid'] is not None else "null",
                        "product": order['product'],
                        "quantity": int(order['quantity']),
                        "request": datetime.datetime.fromtimestamp(self.raw_orders[self.raw_orders['OGid'] == order['OGid']]['request'].iloc[0]).strftime('%Y-%m-%dT%H:%M:%S'),
                        "delivery": datetime.datetime.fromtimestamp(self.raw_orders[self.raw_orders['OGid'] == order['OGid']]['delivery'].iloc[0]).strftime('%Y-%m-%dT%H:%M:%S'),
                        "tasks": tasks})
    output_name = f"{datetime.datetime.fromtimestamp(time.time()).strftime('%m_%d_%H-%M-%S')}_{self.pop['solver'][-1]}_{self.order_name}_{self.fac_name}"
    for c in '[<>:."|?*/\\]':
        output_name = output_name.replace(c, '')
    # print(f"{output_name}:\n{out_json}")
    
    # Save the solved tasks (pickle) and, for real-case runs, the schedule per order (JSON).
    tasks_dir = os.path.join('Data', 'Outputs', 'Tasks')
    schedules_dir = os.path.join('Data', 'Outputs', 'Schedules')
    os.makedirs(tasks_dir, exist_ok=True)
    try:
        safe_session = ''.join(c for c in self.session_name if c not in '<>:"|?*/\\')
        with open(os.path.join(tasks_dir, f"{safe_session}_solved_tasks.pickle"), 'wb') as fh:
            pickle.dump(solved_tasks, fh)
    except Exception as e:
        self.warn(f"save_output: could not pickle the solved tasks ({e}).")
    if self.hard_timespan_flag:
        os.makedirs(schedules_dir, exist_ok=True)
        with open(os.path.join(schedules_dir, output_name + '.json'), 'w') as fh:
            json.dump(out_json, fh, indent=0)