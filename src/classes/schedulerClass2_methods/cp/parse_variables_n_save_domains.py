import collections
from src.classes.schedulerClass2_methods.pre_processing.jobs.build_fake_tasks_2_hint import build_fake_tasks_2_hint

def parse_variables_n_save_domains(self):  # Save variables parsing from the imported model.
    build_fake_tasks_2_hint()
    makespan_start = 0
    makespan_end = 0
    self.reduced_domains = collections.defaultdict(list)
    for i, proto_var in enumerate(self.model.Proto().variables):
        var_name = proto_var.name
        if len(var_name):
            var = self.model.GetIntVarFromProtoIndex(i)
            new_domain = self.solver.response_proto.tightened_variables[i].domain
            if proto_var.domain[0] < new_domain[0] or new_domain[1] < proto_var.domain[0]:
                self.reduced_domains[i] = new_domain
                print(f"Tightened domain for {i}: {var_name} = {new_domain} / {proto_var.domain}")

            if var_name[0] == 't':
                try:
                    task_str = var_name.split('_')[0]
                    task_id = int(task_str.split('t')[1])
                except IndexError as ie:
                    continue
                task = self.tasks.loc[task_id]
                line_indx = int(task['node'].split('L')[1])
                line = self.og_lines.loc[line_indx]
                delivery = self.curr_orders.loc[task['order_id']]['delivery']
                if 'start' in var_name:
                    self.tasks.at[task_id, 'start'] = var
                    self.start_del_diffs = delivery - var
                elif 'end' in var_name:
                    self.tasks.at[task_id, 'end'] = var
                elif 'duration' in var_name:
                    self.tasks.at[task_id, 'duration'] = var
                    self.total_cost += var*line['cost']
                elif 'speed' in var_name:
                    self.tasks.at[task_id, 'speed'] = var
                elif 'quantity' in var_name:
                    self.tasks.at[task_id, 'quantity'] = var
                elif 'is_0' in var_name:
                    self.tasks.at[task_id, 'bool'] = var
            elif 'x_S' in var_name:
                store.buff_sequence[k] = x
            elif 'bt' in var_name[:2]:
                try:
                    task_str = var_name.split('_')[0]
                    k = int(var_name.split('_')[1])
                    task_id = int(task_str.split('t')[1])
                    self.t2bools[task_id][k][0] = var
                except IndexError as ie:
                    continue
            elif 'it' in var_name[:2]:
                try:
                    task_str = var_name.split('_')[0]
                    k = int(var_name.split('_')[1])
                    task_id = int(task_str.split('t')[1])
                    self.t2bools[task_id][k][1] = var
                except IndexError as ie:
                    continue
            elif 'makespan_s' == var_name:
                makespan_start = var
            elif 'makespan_e' == var_name:
                makespan_end = var
    # Define simulated objective.
    self.terms[0] = makespan_end - makespan_start
    self.terms[1] = self.total_cost
    self.terms[2] = self.start_del_diffs
    from src.classes.schedulerClass2_methods.cp.buffer_dynamics import weighted_objective
    self.full_objective = weighted_objective(self)

    aux.timed_print(f"{aux.highlight('OK')}, parsed variables.")
