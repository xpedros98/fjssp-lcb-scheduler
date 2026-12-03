import matplotlib.pyplot as plt
from src.classes.schedulerClass2_methods.plot.get_gantt import get_gantt
from src.classes.schedulerClass2_methods.plot.get_store_ax import get_store_ax

def plot_stores(self, nodes2plot, print_report):  # Plot the stores indexes passed in the input list.
    stores2plot = sorted([int(node.split('S')[1]) for node in nodes2plot if 'S' in node])
    index = self.showing_index
    storesXfig = 6
    iterated_stores = 0
    sequences = []
    product_ks = []
    product_ks_names = []
    ax = None
    self_tasks = self.pop['tasks'][index]
    makespan_start = min(self_tasks['start'])
    makespan_end = max(self_tasks['end'])
    while iterated_stores < len(stores2plot):
        # Create a new figure for the new stores group.
        fig = plt.figure(figsize=(self.plt_width, self.plt_height))

        # Complete the current figure with the corresponding stores.
        drawn_stores = 2
        stores_indxs = []
        while drawn_stores <= storesXfig and iterated_stores < len(stores2plot):
            store_indx = stores2plot[iterated_stores]
            if store_indx in list(self_tasks[0 < self_tasks['quantity']]['in_store']) + list(self_tasks[0 < self_tasks['quantity']]['out_store']):
                store = self.pop['stores'][index][store_indx]
                store_node = f"S{store_indx}"
                ax = get_store_ax(self, store_indx, fig.add_subplot(storesXfig, 1, drawn_stores))
                stores_indxs.append(store_indx)
                ax.set_xlim(makespan_start-1, makespan_end+1)

                # Update references.
                drawn_stores += 1
            iterated_stores += 1

        if ax is not None:
            # Add the X label in the last subplot of the current figure.
            ax.set_xlabel(f"Discrete-time index k")

            # Create a subplot for the Gantt chart.
            ax = get_gantt(self, 0, fig.add_subplot(storesXfig, 1, 1), range(len(self.stores)))
            if print_report: print_report = 0
    return ax
