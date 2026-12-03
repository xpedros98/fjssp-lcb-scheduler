import matplotlib
from matplotlib import lines
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.validate.simulate import simulate_store

def get_store_ax(self, store_indx, ax):  # Plot the monitoring for a specific store in a given ax.
    # Plot quick if required.
    legend_elements = []
    # if len(self.quick_indexes):
    #     quick_store = self.pop['stores'][self.quick_indexes[-1]][store_indx]
    #     curr_plt = ax.plot(list(range(self.timespan)), quick_store.sequence,
    #                        lw=1, color='y', alpha=0.66, label='Quick sequence')
    #     legend_elements['.'] = curr_plt[0]

    # Get the corresponding store class.
    index = self.showing_index
    store = self.pop['stores'][index][store_indx]
    sequence, P_sequence, t_sequence, conflicts_dict = simulate_store(self, store_indx, store, self.pop['tasks'][index])
    
    ax.plot(list(range(len(sequence))), sequence, lw=2, color='k', alpha=0.35)
    legend_elements.append(lines.Line2D([0], [0], lw=2, color='k', alpha=0.35, label='From tasks'))
    ax.set_ylabel('Level')

    # Initialize second axis for the Gantt chart, and plot it first for proper visualization.
    ax2 = ax.twinx()
    ax2.set_ylabel('Machines')
    ax2.set_ylim(0, 3 * max(self.pop['lines'][index]['id']) + 3)
    self_tasks = self.pop['tasks'][index]
    
    for task_id, task in self_tasks[self_tasks['in_store'] == store_indx].iterrows():
        if task['duration'] and task['quantity']:
            line_indx = int(task['node'].split('L')[1])
            line = self.pop['lines'][index].loc[line_indx]
            product = self.pop['orders'][index].loc[task['order_id']]['product']
            ax2.add_patch(matplotlib.patches.Rectangle((task['start'], 3 * line.id + 1),
                                                        task['duration'], 1, alpha=0.7,
                                                        facecolor=self.P2color[product],
                                                        edgecolor='r'))
            # ax2.text(task['start'], 3 * line.id + 1.25, f"t{task_id}", c='k')
            # ax.plot(task['start'] + np.array(range(task['duration']+1)), sequence[task['start']:task['end']+1], lw=2, color=self.P2color[product], alpha=0.66)

    for task_id, task in self_tasks[self_tasks['out_store'] == store_indx].iterrows():
        if task['duration'] and task['quantity']:
            line_indx = int(task['node'].split('L')[1])
            line = self.pop['lines'][index].loc[line_indx]
            product = self.pop['orders'][index].loc[task['order_id']]['product']
            ax2.add_patch(matplotlib.patches.Rectangle((task['start'], 3 * line.id + 1),
                                                        task['duration'], 1, alpha=0.7,
                                                        facecolor=self.P2color[product],
                                                        edgecolor='g'))
            # ax2.text(task['start'], 3 * line.id + 1.25, f"t{task_id}", c='k')
    
    # Plot simulated sequences.
    ax.plot(list(range(len(store.buff_sequence))), store.buff_sequence, lw=2, linestyle='dashed', color='g', alpha=0.5)
    legend_elements.append(lines.Line2D([0], [0], color='g', lw=2, label='From buffers'))

    for k, k_P_list in enumerate(P_sequence):
        unique_k_P_list = set(k_P_list)
        if 0-1 not in unique_k_P_list:
            for i, product in enumerate(unique_k_P_list):
                ax.scatter(k, i/len(unique_k_P_list)*0.1*sequence[k] + sequence[k], c=self.P2color[product], alpha=0.5)
    
    # Plot store limits.
    ax.plot([0, self.timespan], [store.max, store.max], lw=2, color='k', linestyle='dashed', alpha=0.35)
    # ax.plot([0, self.timespan], [0, 0], lw=2, color='r', linestyle='dashed', alpha=0.35)

    # Plot makespan limits.
    makespan_start = min(self_tasks['start'])
    makespan_end = max(self_tasks['end'])
    margin = 0.05 * (max(sequence) - min(sequence))
    
    ax.axis((-1, self.timespan+1, min(0, min(sequence)) - margin, max(sequence) + margin))
    ax.axis([makespan_start - 1, makespan_end + 1, min(0, min(sequence)) - margin, max(sequence) + margin])
    ax.plot([makespan_start, makespan_start],
            [0 - margin, store.max + margin], linestyle='dashed', color='k')
    ax.plot([makespan_end, makespan_end],
            [0 - margin, store.max + margin], linestyle='dashed', color='k')
    # ax.legend(handles=legend_elements, loc='upper left')
    ax.set_title(f"S{store.id}/{store_indx}")
    ax.grid(True)

    return ax
