import time
import copy
import datetime
from zoneinfo import ZoneInfo
import networkx as nx
import pandas as pd
from ortools.sat.python import cp_model
from itertools import permutations
import math
import collections
import numpy as np
import itertools
from colorama import Fore, Back, Style
import random
import matplotlib.colors as mcolors


class VarSolutionPrinter(cp_model.CpSolverSolutionCallback):
    def __init__(self):
        cp_model.CpSolverSolutionCallback.__init__(self)

    def OnSolutionCallback(self):
        print("Solution:")


class MultipleSolutionManager(cp_model.CpSolverSolutionCallback):  # Class to manage all possible solutions found by the ortools solver.
    """Print intermediate solutions."""

    def __init__(self, scheduler):
        cp_model.CpSolverSolutionCallback.__init__(self)
        # self.__scheduler = scheduler
        self.__solution_count = 0
        # self.population = []
        # self.debugging = []
        # self.DB = pd.DataFrame()  # Db for the current solutions.

    def on_solution_callback(self):
        print(highlight(f"{[self.response_proto.best_objective_bound, self.response_proto.objective_value]} -1?"))
        self.__solution_count += 1

        # # Save the debugging variables for each solution to get them afterwards.
        # self.debugging.append([])
        # for v in self.__scheduler.debug_bools:
        #     if not self.Value(v):
        #         self.debugging[-1].append(str(v))
        #     # if self.__scheduler.sols_verbose and str(v) != ';':
        #     #     print(Fore.LIGHTBLUE_EX + '%s=%i\n' % (str(v), self.Value(v)) + Style.RESET_ALL, end=' ')
        #     # self.debugging[-1].append(f'{v}: {self.Value(v)}')
        # for v in self.__scheduler.debug_vars:
        #     self.debugging[-1].append(str(v) + '=' + str(self.Value(v)))

        # self.__scheduler.increase_pop(self, [], 'multiFEAS')

    def solution_count(self):
        return self.__solution_count


def get_non_0_intervals(lst):
    intervals = []
    if 1 < len(lst):
        start_index = 0 if lst[0] else -1
        for i in range(1, len(lst)):
            if lst[i] == 0 and start_index != -1:
                intervals.append((start_index, i-1))
                start_index = -1
            elif start_index == -1 and lst[i]:
                start_index = i
        if start_index != -1:
            intervals.append((start_index, i-1))
        return intervals
    elif len(lst):
        return [(0, 0)]
    else:
        return intervals

def get_0_intervals(lst):
    intervals = []
    if len(lst):
        start_index = 0 if not lst[0] else -1
        for i in range(1, len(lst)):
            if lst[i] and start_index != -1:
                intervals.append((start_index, i-1))
                start_index = -1
            elif start_index == -1 and not lst[i]:
                start_index = i
        if start_index != -1:
            intervals.append((start_index, i-1))
        
    return intervals

def get_colors_dict(input):
        output = {}  # Dict with the input keys containing distinctive colors.
        c = -1
        for key in input:
            c += 1
            if 10 <= c: c = -1  # Keep the variable in the available range, i.e. there can be reapeated colors.
            output[key] = tuple(np.array([int(list(mcolors.TABLEAU_COLORS.values())[c].replace('#', '')[i:i + 2], 16) for i in (0, 2, 4)]) / 255)
            
        return output


def gcd(a, b):  # Function to get the greatest common divisor of two numbers.
    return math.gcd(a, b)


PLANT_TZ = ZoneInfo('Europe/Madrid')  # time zone of every date in the input files (plant local time)


def translate_date(string):  # Translate a date string (plant local time) into UNIX timestamp integer seconds.
    """Elapsed time is computed in the plant's time zone, not the computer's, so results do not depend
    on where the code runs; across a daylight-saving change the real duration is kept (e.g. a 25 h day
    when clocks go back). Accepted formats: dd/mm/YYYY, YYYY-mm-ddTHH:MM:SS, YYYY-mm-dd HH:MM:SS."""
    string = string.split('.')[0]  # Discard fractional seconds (microseconds) if present.
    for fmt in ('%d/%m/%Y', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S'):
        try:
            return int(datetime.datetime.strptime(string, fmt).replace(tzinfo=PLANT_TZ).timestamp())
        except ValueError:
            continue
    raise ValueError(f"unknown date format: {string}")


def get_all_paths(graph, start_vertex, end_vertex, path=[]):  # Function to find all paths from start_vertex to end_vertex in graph.
    path = path + [start_vertex]
    if start_vertex == end_vertex:
        return [path]
    if start_vertex not in graph:
        return []
    paths = []
    for vertex in graph[start_vertex]:
        if vertex not in path:
            extended_paths = get_all_paths(graph, vertex, end_vertex, path)
            for p in extended_paths:
                paths.append(p)
    return paths


def get_parent_nodes(G):  # Function to get a list with the parent nodes of a graph.
    non_parent_nodes = []
    for node in G.keys():
        for node2 in G[node]:
            non_parent_nodes.append(node2)

    parent_nodes = []
    for node in G.keys():
        if node not in non_parent_nodes:
            parent_nodes.append(node)

    return parent_nodes


def get_final_nodes(G):  # Function to get a list with the final nodes of a graph.
    final_nodes = []
    for node in G.keys():
        if len(G[node]) == 0:
            final_nodes.append(node)
    return final_nodes


def highlight(x):
    return Style.BRIGHT + Fore.LIGHTGREEN_EX + str(x) + Style.RESET_ALL


def time_corrector(seconds):
    if seconds >= 3600:
        remaining = seconds % 3600
        if remaining > 0:
            return f"{int((seconds-remaining)/3600)} h & {remaining/60:g} min"
        else:
            return f"{seconds/3600:g} h"
    elif seconds >= 60:
        remaining = seconds % 60
        if remaining > 0:
            return f"{int((seconds-remaining)/60)} min & {remaining:g} s"
        else:
            return f"{seconds/60:g} min"
    else:
        return f"{seconds:g} s"


def timed_print(s, ending='\n'):  # Function to print with the timespan.
    print(f"\n{Fore.LIGHTCYAN_EX}{Back.BLACK}{time.strftime('%H:%M:%S')}>{Style.RESET_ALL} {s}", end=ending)


def dim(a):  # Function returning the dimensions of an array.
    if not type(a) == list:
        return []
    return [len(a)] + dim(a[0])


def get_unique_n_freq(list):  # Function to get the unique elements of a list, as well as their frequencies.
    unique_list = []
    freq_list = []
    for e in list:
        if e in unique_list:
            freq_list[unique_list.index(e)] += 1
        else:
            unique_list.append(e)
            freq_list.append(1)
    
    return unique_list, freq_list


def get_phases(formula):  # Function returning the nodes of a graph ordered by phases (receipt interpretation).
    phases = []
    final_nodes = get_final_nodes(formula)
    curr_nodes = get_parent_nodes(formula)
    next_nodes = []
    if final_nodes == curr_nodes:
        phases.append(curr_nodes)
    else:
        while next_nodes != final_nodes:
            next_nodes = []
            for process in curr_nodes:
                next_nodes += formula[process]
            phases.append(curr_nodes)
            next_nodes, next_freq = get_unique_n_freq(next_nodes)
            curr_nodes = next_nodes
        phases.append(curr_nodes)
    return phases


def get_branches(formula):  # Function returning the branches and their corresponding formula phase indexes.
    branches = []
    branches_indx = []
    phases = get_phases(formula)
    for process_0 in get_parent_nodes(formula):
        branches += [path for path in nx.all_simple_paths(nx.from_dict_of_lists(formula), process_0, 'DEL')]
        branches_indx += [[phases[phase_indx].index(process) for phase_indx, process in enumerate(path)] for path in
                          nx.all_simple_paths(nx.from_dict_of_lists(formula), process_0, 'DEL')]
    return branches, branches_indx


def xappend(input, outputput):  # Function to make an exclusive append, i.e. of unique elements.
    if type(input) == list:
        for e in input:
            if e not in outputput:
                outputput.append(e)
    else:
        try:
            if input not in outputput:
                outputput.append(input)
        except NotImplementedError as nie:
            print(nie)
            print(input)
            outputput.append(input)


def remove_common(a, b):  # Function returning a list of non-repeated elements from two input lists.
    out = []
    for e in a+b:
        if (e in a and e not in b) or (e in b and e not in a):
            out.append(e)
    return out


def save_all_dict_values(dictt, listt):
    for v in dictt.values():
        if type(v) is dict:
            get_all_dict_values(v, listt)
        elif type(v) is list:
            listt += v
        else:
            listt.append(v)


def get_all_dict_values(dictt):
    listt = []
    save_all_dict_values(dictt, listt)
    return listt


def save_x_dict_values(dictt, listt):
    for v in dictt.values():
        if type(v) is dict:
            get_x_dict_values(v, listt)
        elif type(v) is list:
            xappend(v, listt)
        elif type(v) is set:
            xappend(v, listt)
        else:
            xappend(v, listt)


def get_x_dict_values(dictt):
    listt = []
    save_x_dict_values(dictt, listt)
    return listt