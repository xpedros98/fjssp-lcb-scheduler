from src import auxiliar as aux

def reduce_domains(self):
    for i in self.reduced_domains.keys():
        d = self.reduced_domains[i]
        var = self.model.GetIntVarFromProtoIndex(i)
        if d[0] == d[1]:
            self.model.Add(var == d[0])
            self.constr_cnt += 1
        else:
            self.model.Add(d[0] <= var)
            self.model.Add(var <= d[1])
            self.constr_cnt += 2
    aux.timed_print(f"{aux.highlight(len(list(self.reduced_domains.keys())))} reduced domains.")
