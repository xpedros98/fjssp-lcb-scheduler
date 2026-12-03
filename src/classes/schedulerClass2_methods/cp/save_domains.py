import collections
from src import auxiliar as aux

def save_domains(self):
    if len(self.solver.response_proto.tightened_variables):
        self.reduced_domains = collections.defaultdict(list)
        for i, proto_var in enumerate(self.model.Proto().variables):
            var_name = proto_var.name
            new_domain = self.solver.response_proto.tightened_variables[i].domain
            if proto_var.domain[0] < new_domain[0] or new_domain[1] < proto_var.domain[0]:
                self.reduced_domains[i] = new_domain
    
    aux.timed_print(f"Saved domains.")
