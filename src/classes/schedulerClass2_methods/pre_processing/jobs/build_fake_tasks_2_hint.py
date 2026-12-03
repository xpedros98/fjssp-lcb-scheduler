import pandas as pd
from src import auxiliar as aux

def build_fake_tasks_2_hint(self):
    # Build required tasks.
    cnt = -1
    for order_id, order in self.curr_orders.iterrows():
        product = order['product']
        formula = self.formulas[product]
        phases = aux.get_phases(formula)
        q = order['quantity']
        request = order['request']
        delivery = order['delivery']
        buffer_time_start = int(self.O2S_sol[order_id][1]*self.time_in_buffer/self.Ts) if self.kbfba_flag else request
        buffer_time_end = int((self.O2S_sol[order_id][1]+1)*self.time_in_buffer/self.Ts) if self.kbfba_flag else delivery
        
        for path_id in self.O2P_sol[order_id]:
            path_row = self.paths.loc[path_id].to_frame()
            path = path_row['path'].split(self.separator)
            if len(path_row.index) == 1:
                path_id = path_row.index[0]
                lines_path = path_row['lines_path'].split(self.separator)
                stores_path = path_row['stores_path'].split(self.separator)
            else:
                self.warn(f"tasks: {len(path_row.index)} paths...!?\n{path_row}\n{path}\n{product}\n{self.formulas[product]}")

            for phase_indx, line_indx_str in enumerate(lines_path):
                line_indx = int(line_indx_str)
                line = self.lines.loc[line_indx]
                process = phases[phase_indx][0]
                if process != line['process']:
                    self.problem_found(f"fake_hint: process != self.lines.loc[line_indx]['process'] ({process} != {self.lines.loc[line_indx]['process']})")

                # Build tasks' dataframe. Line task.
                cnt += 1
                line_node = f"L{line_indx}"

                # Add I/O tasks to stores.
                in_store_indx = int(stores_path[phase_indx])
                in_store = self.stores[in_store_indx]
                aux.xappend(cnt, in_store.out_tasks)
                if process not in [self.pick_up_process, self.remove_process]:
                    out_store_indx = int(stores_path[phase_indx+1])
                    out_store = self.stores[out_store_indx]
                    aux.xappend(cnt, out_store.in_tasks)
                else:
                    out_store_indx = None

                # Define task.
                line_task = pd.DataFrame({'node': line_node,
                                        'og_line': None,
                                        'process': process,
                                        'order_id': order_id,
                                        'product': product,
                                        'path_id': path_id,
                                        'phase_indx': phase_indx,
                                        'start': 0,
                                        'end': 0,
                                        'duration': 0,
                                        'speed': 0,
                                        'quantity': 0,
                                        'in_store': in_store_indx,
                                        'out_store':out_store_indx,
                                        'bool': None,
                                        'int': None}, index=[cnt])
                self.tasks = pd.concat([self.tasks, line_task])

                self.t2bools[cnt] = [[0, 0] for k in range(self.timespan + 1)]

    aux.timed_print(f"Fake tasks built.")