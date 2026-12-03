import matplotlib.pyplot as plt
import networkx as nx
from IPython.display import display

from src.classes.schedulerClass2_methods.plot.get_active_graph import get_active_graph
from src.classes.schedulerClass2_methods.plot.get_gantt import get_gantt
from src.classes.schedulerClass2_methods.plot.plot_stores import plot_stores

def show_sol(self, index):  # Show solution plots.
    # Save the current showing index for the proper management of the stores monitoring.
    self.showing_index = index
    display(self.pop['tasks'][index])
    activity = self.pop['activity'][index]
    active_nodes = set()
    for sett in activity.values():
        active_nodes |= sett
    active_store_nodes = [node for node in active_nodes if 'S' in node]
    active_store_indxs = [int(node.split('S')[1]) for node in active_nodes if 'S' in node]

    # Show tracked errors.
    for var in self.pop['debugging'][index]:
        print(var)
    
    # Create a figure for the main chart.
    if self.all_stores_monitoring:
        if len(self.pop['stores'][index]):
            plot_stores(self, active_store_nodes, True)

            # Show the products' graphs in a new figure.
            fig = plt.figure(figsize=(self.plt_width, self.plt_height))
            ax = fig.add_subplot(121)
            for enum, listt in enumerate(self.G.LST_lists):
                nx.draw_networkx_nodes(self.G.graph, self.G.pos, ax=ax, nodelist=listt,
                                        node_shape=self.shapes[enum],
                                        alpha=0.8,
                                        node_color=self.G_colors[enum])
            nx.draw_networkx_edges(self.G.graph, self.G.pos, ax=ax, alpha=0.8)
            nx.draw_networkx_labels(self.G.graph, self.G.pos, ax=ax)
            get_active_graph(self, fig, fig.add_subplot(122))
        else:
            self.problem_found(f"show: solution {index} has no associated stores.")
    else:
        fig = plt.figure(figsize=(self.plt_width, self.plt_height))
        ax = get_gantt(self, self.show_sol_verbose, fig.add_subplot(111), active_store_indxs)
        ax.set_xlabel(f"Discrete-time index k")

        # Create a subplot for the system avialable and active graphs.
        fig2 = plt.figure(figsize=(self.plt_width, self.plt_height))
        ax = fig2.add_subplot(111)
        available_nodes = {node for order_id in self.O2P_sol.keys() for path_id in self.O2P_sol[order_id] for node in self.paths.loc[path_id]['path'].split(self.separator)}
        for enum, listt in enumerate(self.G.LST_lists):
            active = set(listt) & available_nodes
            nx.draw_networkx_nodes(self.G.graph, self.G.pos, ax=ax, nodelist=list(active),
                                    node_shape=self.shapes[enum],
                                    alpha=0.8,
                                    node_color=self.G_colors[enum])
            inactive = set(listt) - active
            print(f"INAC: {inactive}")
            nx.draw_networkx_nodes(self.G.graph, self.G.pos, ax=ax, nodelist=list(inactive),
                                    node_shape=self.shapes[enum],
                                    alpha=0.2,
                                    node_color=self.gray)
        nx.draw_networkx_edges(self.G.graph, self.G.pos, ax=ax, alpha=0.8)
        nx.draw_networkx_labels(self.G.graph, self.G.pos, ax=ax)

        fig3 = plt.figure(figsize=(self.plt_width, self.plt_height))
        get_active_graph(self, fig3, fig3.add_subplot(111))
        
        # print(aux.highlight(self.O2P_sol))

    # Adjust hs_pace before 'get_tasks_graph'.
    plt.subplots_adjust(hspace=0.33)

    # if self.modelling_case != 3 and not index in self.quick_indexes: get_tasks_graph(self)

    # Plot.
    plt.show()
    plt.close()
