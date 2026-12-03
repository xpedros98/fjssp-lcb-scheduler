"""Entry point of the FJSSP-LCB scheduler.

Choose the instance below: a plant file in Data/Factories (fac_name) and an orders file in Data/Orders (order_name).
  * demonstrative instance: fac_name = "demo_fac", order_name = "demoo";
  * your own case: any shop and orders files written in the same JSON format.
Method, pre-processing and solver settings are set in Scheduler.__init__ (src/classes/schedulerClass2.py)
or overridden afterwards on the `sc` object (e.g. sc.automatic_mode, sc.live_fix_flag).
"""
import os
import time
from pathlib import Path
import pandas as pd
from colorama import Fore, Back, Style
import src.classes.schedulerClass2 as sClass
import src.auxiliar as aux
from src.classes.schedulerClass2_methods.fb import final_print
from src.classes.schedulerClass2_methods.fb import save_output
from src.classes.schedulerClass2_methods.pre_processing.jobs.organize_orders import sort_orders_by_Q


def main():
    os.chdir(Path(__file__).parent)  # Paths are relative to this folder.

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)

    # · INSTANCE ·
    fac_name = "demo_fac"          # Data/Factories/<fac_name>.json
    order_name = "demoo"           # Data/Orders/<order_name>.json

    sc = sClass.Scheduler(fac_name, order_name)
    if fac_name.startswith('plant'):  # real case: common 24 h window and schedule files in Data/Outputs/Schedules
        sc.hard_timespan_flag = True
    sc.initialize()
    sc.absolute_starting = time.time()
    sc.optimizations_cnt = -1

    if not sc.problems:
        sc.reset()

    if not sc.problems:
        aux.timed_print('Data from: ' + Fore.MAGENTA + order_name + Style.RESET_ALL +
                        ' and ' + Fore.MAGENTA + fac_name + Style.RESET_ALL + ' is ready!')
        s = f"{sc.blankspaces}Starting optimization... {aux.highlight(sc.automatic_mode)}"
        if sc.debugging_flag:
            s += f" {Back.LIGHTRED_EX}{Fore.BLUE}[DEBUGGING]{Style.RESET_ALL}"
        print(s)

        sort_orders_by_Q(sc)
        sc.optimize()

        if sc.hard_timespan_flag:
            save_output(sc)
        if sc.final_print_flag:
            final_print(sc)

    return sc


if __name__ == '__main__':
    main()
