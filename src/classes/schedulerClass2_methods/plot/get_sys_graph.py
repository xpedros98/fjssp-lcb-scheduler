import time
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import networkx as nx
import collections
from colorama import Fore, Style
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.pre_processing.jobs.organize_orders import suite_Ts2jobs
from src.classes.schedulerClass2_methods.pre_processing.jobs.organize_orders import jblsh
from src.classes.GraphClass import GraphClass
import math

def get_sys_graph(self, k=0):  # Build system graphs (a real layout one showing the nodes' usage, and other showing the full indexed layout).
    start = time.time()
    self.get_sys_cnt += 1

    # Create a figure and get its dimensions.
    fig = plt.figure(figsize=(self.plt_width, self.plt_height))
    ax_id = fig.add_subplot(1, 2, 1)
    ax = fig.add_subplot(1, 2, 2)
    max_width = self.plt_width
    max_height = self.plt_height

    # Initialize variables for the ids based graph.
    Gid = nx.DiGraph()
    pos_id = {}
    id_node2level = collections.defaultdict(int)
    L_id_nodes = set()
    S_id_nodes = set()
    T_id_nodes = set()

    # Initialize variables for the indexes based graph.
    G = nx.DiGraph()
    pos = {}
    self.node2level = collections.defaultdict(int)
    L_nodes = set()
    S_nodes = set()
    T_nodes = set()

    # Compute both graphs.
    self.freqs = collections.defaultdict(int)
    for product in self.P2del2q.keys():
        phases = aux.get_phases(self.formulas[product])
        for phase_indx, phase in enumerate(phases):
            phase_indx = (phase_indx + 1) * 3  # To differentiate I/O stores by height.
            # Save the nodes and edges.
            for process in phase:
                try:
                    for line_indx, line in self.lines[self.lines['process'] == process].iterrows():
                        line_id = line.id
                        line_node = 'L' + str(line_indx)
                        if process not in [self.pick_up_process, self.remove_process]:
                            L_id_node = 'L' + str(line_id)
                            L_id_nodes.add(L_id_node)
                            L_nodes.add(line_node)
                            id_node2level[L_id_node] = max(phase_indx - 1, id_node2level[L_id_node])
                            self.node2level[line_node] = max(phase_indx - 1, self.node2level[line_node])
                        elif product in line['product'].split(self.separator):
                            L_id_node = 'T' + str(line_id)
                            T_id_nodes.add(L_id_node)
                            T_nodes.add(line_node)
                            id_node2level[L_id_node] = max(phase_indx - 1, id_node2level[L_id_node])
                            self.node2level[line_node] = max(phase_indx - 1, self.node2level[line_node])
                        else:
                            continue
                        self.freqs[L_id_node] += 1

                        # Input stores.
                        for store_indx_str in line['in_stores'].split(self.separator):
                            try:
                                store_indx = int(store_indx_str)
                                store = self.stores[store_indx]

                                S_id_node = 'S' + str(store.id)
                                Gid.add_edge(S_id_node, L_id_node)
                                S_id_nodes.add(S_id_node)
                                self.freqs[S_id_node] += 1

                                id_node2level[S_id_node] = min(phase_indx - 2, id_node2level[S_id_node])

                                store_node = 'S' + store_indx_str
                                G.add_edge(store_node, line_node)
                                S_nodes.add(store_node)

                                self.node2level[store_node] = min(phase_indx - 2, self.node2level[store_node])
                            except ValueError as ve:
                                self.warn(f"no input stores found for L{line.id}/{line_indx}-{process}... Usually fails due to erroneous reduction.")
                                pass

                        # Output stores.
                        if process not in [self.pick_up_process, self.remove_process]:
                            for store_indx_str in line['out_stores'].split(self.separator):
                                try:
                                    store_indx = int(store_indx_str)
                                    try:
                                        store = self.stores[store_indx]
                                    except IndexError as ie:
                                        print(ie)
                                        pass

                                    S_id_node = 'S' + str(store.id)
                                    Gid.add_edge(L_id_node, S_id_node)
                                    S_id_nodes.add(S_id_node)
                                    self.freqs[S_id_node] += 1

                                    id_node2level[S_id_node] = max(phase_indx, id_node2level[S_id_node])

                                    store_node = 'S' + store_indx_str
                                    G.add_edge(line_node, store_node)
                                    S_nodes.add(store_node)

                                    self.node2level[store_node] = max(phase_indx, self.node2level[store_node])
                                except ValueError as ve:
                                    self.warn(f"no output stores found for L{line.id}/{line_indx}-{process}...")
                                    pass
                except KeyError as ke:
                    print(f"'get_sys_graph': {ke}")
                    pass

    # Perform the positioning.
    tuples = [(id_node2level, pos_id), (self.node2level, pos)]
    for tup in tuples:
        levels, levels_freqs = aux.get_unique_n_freq(tup[0].values())
        nodes_counter = collections.defaultdict(int)
        height = max_height / (2 * max(levels))
        for node in tup[0].keys():
            curr_level = tup[0][node]
            freq = levels_freqs[levels.index(curr_level)]
            nodes_counter[curr_level] += 1
            width = max_width / freq
            curr_width = max_width - (width * nodes_counter[curr_level]) + width / 2
            curr_height = max_height - (height * 2 * curr_level)
            tup[1][node] = (curr_width, curr_height)

    # Plot ids based graph.
    ax_id.set_title('ORIGINAL PLANT (usage-highlighted)')
    lists = [L_id_nodes, S_id_nodes, T_id_nodes]
    Gid_degrees = Gid.degree()
    for enum, listt in enumerate(lists):
        f_list = [self.freqs[node] for node in listt]
        nx.draw_networkx_nodes(Gid, pos_id, ax=ax_id, nodelist=listt, node_shape=self.shapes[enum],
                            alpha=0.8,
                            node_color=[
                                np.array([1, 1, 1]) - self.freqs[node] / max(f_list) * np.array([0, 0.7, 1]) for
                                node in listt],
                            node_size=[Gid_degrees[node] * 100 for node in listt])
    nx.draw_networkx_edges(Gid, pos_id, ax=ax_id, alpha=0.8)
    nx.draw_networkx_labels(Gid, pos_id, ax=ax_id)
    ax_id.axis([-1, max_width + 1, -1, max_height + 1])
    self.Gid = GraphClass(f"Ids G #{self.get_sys_cnt}", Gid, lists, pos_id, self.freqs)

    # Plot indexes based graph.
    ax.set_title(f"PROCESSED PLANT (state at k={k})")
    lists = [L_nodes, S_nodes, T_nodes]

    for enum, listt in enumerate(lists):
        if not self.buffers_content_graph_flag:
            nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=listt, node_shape=self.shapes[enum],
                                alpha=0.8,
                                node_color=self.G_colors[enum])
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.8)
    nx.draw_networkx_labels(G, pos, ax=ax)
    ax.axis([-1, max_width + 1, -1, max_height + 1])
    self.G = GraphClass(f"Indexed G #{self.get_sys_cnt}", G, lists, pos)
    
    if self.buffers_content_graph_flag:
        patch_w = 0.5
        patch_h = 0.5
        c_offset = 0.25
        for i, node in enumerate(S_nodes):
            store_indx = int(node.split('S')[1])
            store = self.stores[store_indx]
            if k < len(store.buff_sequence) and store.buff_sequence[k]:
                ax.add_patch(matplotlib.patches.Rectangle(np.array(pos[node])-c_offset, patch_w, patch_h, alpha=0.7, facecolor=(1,1,1), edgecolor=self.P2color[store.P_sequence[k][0]] if len(store.P_sequence[k]) == 1 and store.P_sequence[k][0] in self.P2color.keys() else (1,0,0)))
                level_h = patch_h*store.initial_stock/store.max
                ax.add_patch(matplotlib.patches.Rectangle(np.array(pos[node])-c_offset, patch_w, level_h, alpha=0.7, facecolor=self.P2color[store.P_sequence[k][0]] if len(store.P_sequence[k]) == 1 and store.P_sequence[k][0] in self.P2color.keys() else (1,0,0)))
            else:
                ax.add_patch(matplotlib.patches.Rectangle(np.array(pos[node])-c_offset, patch_w, patch_h, alpha=0.7, facecolor=(1,1,1), edgecolor=(0,0,0)))
            
            # # Add product labels for the initial stores.
            # if store_indx in aux.get_x_dict_values(self.P2initial_stores):
            #     ax.text(pos[node][0], pos[node][1]+(0.01*i), f"{store.initial_product}", c=self.P2color[store.initial_product])


    # # Highlight final stores.
    # nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=[f"S{i}" for i in aux.get_x_dict_values(self.P2final_stores)],
    #                         node_shape=self.shapes[1],
    #                         alpha=0.8,
    #                         edgecolors='r')

    # Save data for the GUI.
    # if self.get_sys_cnt == 0:  # First, save original graphs.
    #     self.og_Gid = GraphClass("Original ids graph", Gid, [L_id_nodes, S_id_nodes, T_id_nodes], pos_id, self.freqs)
    #     self.og_G = GraphClass("Original indexed graph", G, [L_nodes, S_nodes, T_nodes], pos)
    #     pickle.dump(self.og_G, open(f"Data\\Sessions\\{self.session_name}/og_G.pickle", 'wb'))
    #     pickle.dump(self.og_Gid, open(f"Data\\Sessions\\{self.session_name}/og_Gid.pickle", 'wb'))
    #     pickle.dump(self.og_orders, open(f"Data\\Sessions\\{self.session_name}/og_orders.pickle", 'wb'))
    #     pickle.dump(self.og_lines, open(f"Data\\Sessions\\{self.session_name}/og_lines.pickle", 'wb'))
    #     pickle.dump(self.stores, open(f"Data\\Sessions\\{self.session_name}/stores.pickle", 'wb'))
    #     pickle.dump(self.og_P2initial_stores, open(f"Data\\Sessions\\{self.session_name}/og_P2initial_stores.pickle", 'wb'))
    #     pickle.dump(self.og_P2final_stores, open(f"Data\\Sessions\\{self.session_name}/og_P2final_stores.pickle", 'wb'))
    #     # plt.savefig(f"Sys_graphs/sys_graph_{self.get_sys_cnt}.png")
    #     # plt.show()

    if self.show_sys_graph_flag:
        self.warn("Here showingg")
        plt.show()
        plt.close()

    if self.optimizations_cnt < 0:  # Only 1st iteration.
        aux.timed_print('System graph built. Building paths...')

        # Build paths db.
        self.paths = pd.DataFrame(columns=['product', 'branch', 'path', 'lines_path', 'stores_path', 'full_q_makespan', 'min_capacity', 'using_bool'])
        self.S_levels = pd.DataFrame(columns=['store_indx', 'level', 'product'])
        self.total_slowest_mk = 0
        cnt = 0
        self.P2S_bounds = collections.defaultdict(list)
        for product in self.P2color.keys():
            phases = aux.get_phases(self.formulas[product])
            branches, branches_indx = aux.get_branches(self.formulas[product])
            slowest_mk = 0
            min_capacity = self.max_capacity
            max_capacity = 0
            cnt2 = -1
            for initial_store_indx in self.P2initial_stores[product]:  # Parent nodes.
                for line_indx, truck in self.lines[self.lines['process'] == self.pick_up_process].iterrows():  # Final nodes.
                    if product in truck['product'].split(self.separator):
                        try:
                            for enum, path in enumerate(nx.all_simple_paths(self.G.graph, f"S{initial_store_indx}", f"L{line_indx}")):
                                cnt += 1
                                cnt2 += 1
                                capacities = []
                                lines_path = []
                                stores_path = []
                                speeds = []
                                processes = []
                                curr_level = 0
                                path_is_complete = True
                                for node in path:
                                    if path_is_complete:
                                        if 'S' in node:
                                            store_indx_str = node.split('S')[1]
                                            store_indx = int(store_indx_str)
                                            store = self.stores[store_indx]
                                            capacities.append(store.max)
                                            stores_path.append(store_indx_str)
                                            if product not in store.products:  # Path not expected to deal with this product.
                                                path_is_complete = False
                                                break

                                            if not cnt2: max_capacity = store.max
                                            if store.max < min_capacity:
                                                min_capacity = store.max
                                            elif max_capacity < store.max:
                                                max_capacity = store.max

                                            # Save the corresponding store level.
                                            if not len(self.S_levels[(self.S_levels['store_indx'] == store_indx) &
                                                                    (self.S_levels['level'] == curr_level) &
                                                                    (self.S_levels['product'] == product)].index):
                                                self.S_levels = pd.concat([self.S_levels,
                                                                        pd.DataFrame({'store_indx': store_indx,
                                                                                        'level': curr_level,
                                                                                        'product': product},
                                                                                        index=[self.S_levels.shape[0]])])
                                        elif 'L' in node:
                                            line_indx_str = node.split('L')[1]
                                            line_indx = int(line_indx_str)
                                            line = self.lines.loc[line_indx]
                                            speed = int(math.floor(line['speed']))

                                            if line['process'] in phases[curr_level]:
                                                lines_path.append(line_indx_str)
                                                processes.append(line['process'])
                                                speeds.append(speed)
                                            else:
                                                path_is_complete = False
                                                break
                                            curr_level += 1
                                        else:
                                            self.problem_found(f"val_sys: unexpected node {node}. _(¿¬.¬?)_")
                                            continue

                                # Ensure the considered paths to include all the required processes.
                                if path_is_complete:
                                    q = int(math.ceil(sum(self.curr_orders['quantity']) if len(self.curr_orders.index) else 0))
                                    full_q_makespan = sum([math.ceil(q / s) for s in speeds])
                                    if slowest_mk < full_q_makespan:
                                        slowest_mk = full_q_makespan
                                    for i, branch in enumerate(branches):  # Iterate branches to check the one to which corresponds the current path.
                                        if sorted(branch) == sorted(processes):
                                            if len(lines_path) != len(stores_path): self.problem_found(f" 'val_sys': inconsistent number of lines and stores in {path}.")
                                            path_id = self.paths.shape[0]
                                            db = self.paths[(self.paths['product'] == product) &
                                                            (self.paths['branch'] == self.separator.join(processes)) &
                                                            (self.paths['path'] == self.separator.join(path)) &
                                                            (self.paths['lines_path'] == self.separator.join(lines_path)) &
                                                            (self.paths['stores_path'] == self.separator.join(stores_path)) &
                                                            (self.paths['full_q_makespan'] == full_q_makespan) &
                                                            (self.paths['min_capacity'] == min(capacities))]
                                            if not len(db.index):
                                                self.paths = pd.concat([self.paths,
                                                                        pd.DataFrame({'product': product,
                                                                                    'branch': self.separator.join(processes),
                                                                                    'path': self.separator.join(path),
                                                                                    'lines_path': self.separator.join(lines_path),
                                                                                    'stores_path': self.separator.join(stores_path),
                                                                                    'full_q_makespan': full_q_makespan,
                                                                                    'min_capacity': min(capacities),
                                                                                    'using_bool': 0},
                                                                                    index=[path_id])])

                                                for i in range(len(processes)):                                            
                                                    line_indx = int(lines_path[i])
                                                    if self.og_lines.loc[line_indx]['product'] == '':
                                                        self.og_lines.at[line_indx, 'product'] = product
                                                    else:
                                                        Ps = self.og_lines.loc[line_indx]['product'].split(self.separator)
                                                        aux.xappend(product, Ps)
                                                        self.og_lines.at[line_indx, 'product'] = self.separator.join(Ps)
                        except nx.exception.NodeNotFound as nnf:
                            print(nnf)
                            pass
            
            self.total_slowest_mk += slowest_mk
            self.P2S_bounds[product] = [min_capacity, max_capacity]

        aux.timed_print(f"Paths built rt: {aux.time_corrector(time.time() - start)}. Mk w/ blocking: {Fore.YELLOW}{aux.time_corrector(self.total_slowest_mk * self.Ts)}{Style.RESET_ALL}{Style.RESET_ALL} out of {Fore.YELLOW}{aux.time_corrector(self.timespan * self.Ts)} (#paths={Fore.LIGHTRED_EX}{len(self.paths.index)}{Style.RESET_ALL}/{cnt})")

        # Organize orders by bathcing, streaming, and suitable Tss.
        jblsh(self)
        suite_Ts2jobs(self)

        # Re-freeze the factory snapshot now that jblsh/S-bounds have finalized the order set.
        # The snapshot taken in initialize() predates this split, so its index lacks the
        # split-off chunks (new max+1 ids). update_Ts rescales by this snapshot's index, so any
        # order absent from it was silently skipped and kept its stale (un-rescaled) delivery,
        # which is why one CP model's curr_orders could mix two Ts scales. Re-taking it here, at
        # base Ts, aligns the snapshot index with the live og_orders. The self.Ts guard keeps a
        # mid-optimization rescale from ever being frozen as the base (this block is also gated by
        # optimizations_cnt < 0 above, so it only runs on the first build).
        if self.Ts == self.factory_data_Ts:
            self.factory_og_orders = self.og_orders.copy()
            self.factory_og_lines  = self.og_lines.copy()
