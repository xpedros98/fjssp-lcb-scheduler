import matplotlib
import io
import pickle
import numpy as np
from matplotlib import lines
from colorama import Fore, Style
from src import auxiliar as aux

def get_gantt(self, verbose_flag, ax, stores_indxs=[]):  # Build the Gantt chart of a concrete solution in a given ax.
    # Select the relevant individual.
    index = self.showing_index
    if self.modelling_case == 3:
        height = max(self.pop['lines'][index]['id']) + 1

        # Compute tasks' Gantt chart.
        legend_elements = []
        self_tasks = self.pop['tasks'][index]
        P2color = aux.get_colors_dict(range(max(list(self.curr_orders['product']))+1))
        for task_id, task in self_tasks.iterrows():
            node = task['node']
            order_id = task['order_id']
            if task['duration'] and task['quantity']:
                line_indx = int(node.split('L')[1])
                line = self.pop['lines'][index].loc[line_indx]
                ax.add_patch(matplotlib.patches.Rectangle((task['start'], line.id),
                                                            task['duration'], 1, alpha=0.7,
                                                            facecolor=P2color[order_id],
                                                            edgecolor='k'))
                
                # for k, tup in enumerate(self.t2bools[task_id]):
                #     if self.solver.Value(tup[0]):
                #         ax.scatter(k, 3 * line.id + 1.5, marker='x', c=self.infinite_color, alpha=0.5)

                if task['phase_indx']:
                    db = self_tasks[(self_tasks['order_id'] == order_id) &
                                    (self_tasks['phase_indx'] == task['phase_indx']-1) &
                                    (0 < self_tasks['duration'])]
                    if len(db.index) == 1:
                        prev_task = db.iloc[0]
                        prev_line_indx = int(prev_task['node'].split('L')[1])
                        prev_line = self.pop['lines'][index].loc[prev_line_indx]
                        # ax.arrow(prev_task['end'], prev_line.id+.5, task['start']-prev_task['end'], (line.id+.5)-(prev_line.id+.5), color=P2color[order_id])
                    else:
                        self.warn(f"'MULTIPLE ARROWS': O{order_id}-{task['phase_indx']-1}-{phases[task['phase_indx']-1][0]}-{task['path_id']}?\n{db}\n")
                        for task_id, prev_task in db.iterrows():
                            prev_line_indx = int(prev_task['node'].split('L')[1])
                            prev_line = self.pop['lines'][index].loc[prev_line_indx]
                            # ax.arrow(prev_task['end'], prev_line.id+.5, task['start']-prev_task['end'], (line.id+.5)-(prev_line.id+.5), color=(1,0,0))

        # Plot makespan limits.
        makespan_start = min(self_tasks['start'])
        makespan_end = max(self_tasks['end'])
        makespan = makespan_end - makespan_start
        ax.plot([makespan_start, makespan_start], [-1, height], linestyle='dashed', color='k')
        ax.plot([makespan_end, makespan_end], [-1, height], linestyle='dashed', color='k')
        ax.axis((-1, self.pop['timespan'][index]+1, -1, height))
        # ax.axis(((makespan_start - 1)*0.9, makespan_end + 1, -1, height))

        # Finishing touches.
        # ax.legend(handles=legend_elements + 
        #         [matplotlib.patches.Rectangle((0, 0), 0, 0, facecolor=P2color[P], label=P) for P in list(self.curr_orders['product'].unique())],
        #         loc='upper left')
        s = f"{index} | Ts: {aux.time_corrector(self.pop['Ts'][index])} | M: {makespan}/{self.large_limit} | RT: {aux.time_corrector(self.pop['runtime'][index])}/{aux.time_corrector(self.pop['timeout'][index])}"  # \n (colored by products)"  # | Cost: {self.terms[-6]} €
        if index in self.quick_indexes:
            s = f"[QUICK] Sol.: " + s
        else:
            s = f"Sol.: " + s

    else: # NORMAL.
        height = 3 * max(self.pop['lines'][index]['id']) + 3

        # Compute tasks' Gantt chart.
        legend_elements = []
        self_tasks = self.pop['tasks'][index]
        for task_id, task in self_tasks.iterrows():
            node = task['node']
            order_id = task['order_id']
            order = self.pop['orders'][index].loc[order_id]
            product = order['product']
            process = task['process']
            phases = aux.get_phases(self.formulas[product])
            if task['duration'] and task['quantity']:
                if 'L' in node:
                    line_indx = int(node.split('L')[1])
                    line = self.pop['lines'][index].loc[line_indx]
                    ax.add_patch(matplotlib.patches.Rectangle((task['start'], 3 * line.id + 1),
                                                                task['duration'], 1, alpha=0.7,
                                                                facecolor=self.P2color[product] if product in self.P2color.keys() else (1,0,0),
                                                                edgecolor='k'))
                    
                    if self.show_speeds_n_processes: ax.text(task['start'], 3 * line.id + 1, f"O{order_id}-{task['phase_indx']} {process}: {task['speed']}/{line['speed']}", c='k')
                    
                    # for k, tup in enumerate(self.t2bools[task_id]):
                    #     if self.solver.Value(tup[0]):
                    #         ax.scatter(k, 3 * line.id + 1.5, marker='x', c=self.infinite_color, alpha=0.5)

                    if task['phase_indx']:
                        db = self_tasks[(self_tasks['order_id'] == order_id) &
                                        (self_tasks['phase_indx'] == task['phase_indx']-1) &
                                        (self_tasks['path_id'] == task['path_id']) &
                                        (self_tasks['process'] == phases[task['phase_indx']-1][0]) &
                                        (self_tasks['out_store'] == task['in_store']) &
                                        (0 < self_tasks['duration'])]
                        if len(db.index) == 1:
                            prev_line_indx = int(db['node'].values[0].split('L')[1])
                            prev_line = self.pop['lines'][index].loc[prev_line_indx]
                            ax.arrow(db['end'].values[0], 3*prev_line.id+1.5, task['start']-db['end'].values[0], (3*line.id+1.5)-(3*prev_line.id+1.5), color=self.O2color[order_id])
                        else:
                            self.warn(f"'get_gantt': O{order_id}-{task['phase_indx']-1}-{phases[task['phase_indx']-1][0]}-{task['path_id']}?\n{db}\n")
                            for task_id, prev_task in db.iterrows():
                                prev_line_indx = int(prev_task['node'].split('L')[1])
                                prev_line = self.pop['lines'][index].loc[prev_line_indx]
                                ax.arrow(prev_task['end'], 3*prev_line.id+1.5, task['start']-prev_task['end'], (3*line.id+1.5)-(3*prev_line.id+1.5), color=self.O2color[order_id])
                    
                elif 'S' in node:
                    if int(node.split('S')[1]) in stores_indxs:
                        line_indx = int(task['og_line'].split('L')[1])
                        line = self.pop['lines'][index].loc[line_indx]
                        if 'IN' in process:
                            ax.add_patch(matplotlib.patches.Rectangle((task['start'], 3 * line.id),
                                                                        task['duration'], 1, alpha=0.7,
                                                                        facecolor=self.P2color[product] if product in self.P2color.keys() else (1,0,0),
                                                                        edgecolor='g'))

                        elif 'OUT' in process:
                            ax.add_patch(matplotlib.patches.Rectangle((task['start'], 3 * line.id + 2),
                                                                        task['duration'], 1, alpha=0.7,
                                                                        facecolor=self.P2color[product] if product in self.P2color.keys() else (1,0,0),
                                                                        edgecolor='r'))
                        else:
                            self.problem_found(f"unknown process {process} for O{order_id}-{node}.")
                else:
                    self.problem_found(f"unknown node {node} for O{order_id}.")

                if verbose_flag: print(
                    self.blankspaces + Fore.CYAN + f"t{task_id}:" + Style.RESET_ALL)
                if verbose_flag: print(self.blankspaces + f"    Node: {node}")
                if verbose_flag: print(self.blankspaces + f"    Start: {task['start']}")
                if verbose_flag: print(self.blankspaces + f"    End: {task['end']}")
                if verbose_flag: print(self.blankspaces + f"    Duration: {task['duration']}")
                if verbose_flag: print(self.blankspaces + f"    Quantity: {task['quantity']}")
                if verbose_flag: print(self.blankspaces + f"    Speed: {task['speed']}")
            
            elif task['duration'] or task['quantity']:
                line_indx = int(node.split('L')[1])
                line = self.pop['lines'][index].loc[line_indx]
                ax.add_patch(matplotlib.patches.Rectangle((task['start'], line.id),
                                                            task['duration'], 1, 
                                                            alpha=0.25, 
                                                            hatch='\\\\|//',
                                                            facecolor=(0,0,0),
                                                            edgecolor='k'))

        # Add lines as the request and delivery times for each order; and create a legend to identify the colors.
        for order_id, order in self.pop['orders'][index].iterrows():
            product = order['product']
            request = order['request']
            delivery = order['delivery']
            ax.plot([request, request], [-1, height], color=self.O2color[order_id])
            ax.plot([delivery, delivery], [-1, height], color=self.O2color[order_id])
            legend_elements.append(lines.Line2D([0], [0], color=self.O2color[order_id], lw=2, label=f"Job {order_id}"))

        # Plot makespan limits.
        makespan_start = min(self_tasks['start'])
        makespan_end = max(self_tasks['end'])
        makespan = makespan_end - makespan_start
        ax.plot([makespan_start, makespan_start], [-1, height], linestyle='dashed', color='k')
        ax.plot([makespan_end, makespan_end], [-1, height], linestyle='dashed', color='k')
        # ax.axis((-1, self.timespan+1, -1, height))
        ax.axis((-1, self.pop['timespan'][index]+1, -1, height))

        # Finishing touches.
        ax.set_yticks([i for i in range(3*len(self.og_lines.index)) if (i-1)/3 in self.og_lines.index])
        ax.set_yticklabels([f"L{int((i-1)/3)}-{self.og_lines.loc[int((i-1)/3)]['process']}" for i in range(3*len(self.og_lines.index)) if (i-1)/3 in self.og_lines.index])
        ax.set_xticks([int(v) for v in np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 10)])
        
        # if len(self.pop['orders'][index].index) < 10 and self.modelling_case not in [2, 3]:
        #     ax.legend(handles=legend_elements + 
        #         [matplotlib.patches.Rectangle((0, 0), 0, 0, facecolor=self.P2color[P] if P in self.P2color.keys() else (1,0,0), label=P) for P in list(self.curr_orders['product'].unique())],
        #         loc='upper left')
        s = f"{index} | Ts: {aux.time_corrector(self.pop['Ts'][index])} | M: {aux.time_corrector(makespan * self.pop['Ts'][index])}/{aux.time_corrector(self.pop['timespan'][index] * self.pop['Ts'][index])} | RT: {aux.time_corrector(self.pop['runtime'][index])}/{aux.time_corrector(self.pop['timeout'][index])}"  # \n (colored by products)"  # | Cost: {self.terms[-6]} €
        if index in self.quick_indexes:
            s = f"[QUICK] Sol.: " + s
        else:
            s = f"Sol.: " + s

    ax.set_title(s)
    ax.set_ylabel('Machines')
    ax.grid(True)

    # Deep copy the entire figure
    buf = io.BytesIO()
    pickle.dump(ax.figure, buf)
    buf.seek(0)
    fig2 = pickle.load(buf)
    ax2 = fig2.axes[0]
    ax2.axis(((makespan_start - 1)*0.9, makespan_end + 1, -1, height))
    ax2.set_xticks([int(v) for v in np.linspace(ax2.get_xlim()[0], ax2.get_xlim()[1], 10)])
    ax2.set_xlabel(f"Discrete-time index k")

    return ax
