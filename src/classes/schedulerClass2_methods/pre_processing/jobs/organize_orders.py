from ortools.sat.python import cp_model
import math
import collections
import pandas as pd
from src import auxiliar as aux

def sort_orders_by_Q(self):  # Sort and save orders for the chaining optimization.
    if len(self.og_orders.index):
        self.og_orders = self.og_orders.sort_values(by=['quantity'], ascending=[self.ascending_q_bool]).copy()
    self.Oids_groups_by_Q = [[]]
    for i in self.og_orders.index.tolist():
        if len(self.Oids_groups_by_Q[-1]) < self.n_orders_chained:
            self.Oids_groups_by_Q[-1].append(i)
        else:
            self.Oids_groups_by_Q.append([i])

def jblsh(self):  # Job Batching & Lot Streaming Heuristic.
    aux.timed_print(f"JBLSH...")

    new_orders = pd.DataFrame()
    if self.same_P_jobs_batch_flag:
        self.id2OGid = collections.defaultdict(list)
        for product in self.og_orders['product'].unique():
            total_q = (sum(self.og_orders[self.og_orders['product'] == product]['quantity']) if len(self.og_orders.index) else 0)
            new_order = self.og_orders[self.og_orders['product'] == product].iloc[0]
            new_order['quantity'] = total_q
            new_orders = pd.concat([new_orders, pd.DataFrame(new_order).T], ignore_index=True)
            self.id2OGid[len(self.og_orders)-1] = self.og_orders[self.og_orders['product'] == product].index.tolist()
        
        if len(new_orders.index) != len(self.og_orders.index):
            self.warn(f"Initial joining same-product orders from {len(self.og_orders.index)}->{aux.highlight(len(new_orders.index))}.")
    elif self.lot_streaming_flag or self.informed_lot_streaming_flag:
        cnt = -1
        if self.informed_lot_streaming_flag:
            for product in self.og_orders['product'].unique():
                lines_speeds = []
                for process in aux.get_phases(self.formulas[product])[0]:  # Consider the first phase processes to get the relevant lines.
                    lines = self.lines[self.lines['process'] == process]
                    if len(lines.index):
                        line = lines.iloc[0]
                        lines_speeds.append(line['speed'])
                lot_quantity = min(lines_speeds)
                for og_order_id, og_order in self.og_orders[self.og_orders['product'] == product].iterrows():
                    q = og_order['quantity']
                    req = og_order['request']
                    dely = og_order['delivery']
                    while lot_quantity < q:
                        cnt += 1
                        df = pd.DataFrame({'product': product,
                                            'quantity': lot_quantity,
                                            'request': req,
                                            'delivery': dely,
                                            'OGid': og_order['OGid'] if 'OGid' in og_order.keys() else 0}, index=[cnt])
                        new_orders = pd.concat([new_orders, df])  # Build the orders' dataframe.
                        q -= lot_quantity
                    
                    if q:
                        cnt += 1
                        df = pd.DataFrame({'product': product,
                                            'quantity': q,
                                            'request': req,
                                            'delivery': dely,
                                            'OGid': og_order['OGid'] if 'OGid' in og_order.keys() else 0}, index=[cnt])
                        new_orders = pd.concat([new_orders, df])  # Build the orders' dataframe.
        else:
            for order_id, order in self.og_orders.iterrows():
                product = order['product']
                q = order['quantity']
                req = order['request']
                dely = order['delivery']
                while self.lot_quantity < q:
                    cnt += 1
                    df = pd.DataFrame({'product': product,
                                        'quantity': self.lot_quantity,
                                        'request': req,
                                        'delivery': dely,
                                        'OGid': order['OGid'] if 'OGid' in order.keys() else 0}, index=[cnt])
                    new_orders = pd.concat([new_orders, df])  # Build the orders' dataframe.
                    q -= self.lot_quantity
                
                if q:
                    cnt += 1
                    df = pd.DataFrame({'product': product,
                                        'quantity': q,
                                        'request': req,
                                        'delivery': dely,
                                        'OGid': order['OGid'] if 'OGid' in order.keys() else 0}, index=[cnt])
                    new_orders = pd.concat([new_orders, df])  # Build the orders' dataframe.0
        if len(new_orders.index) != len(self.og_orders.index):
            aux.timed_print(f"{len(self.og_orders.index)}->{aux.highlight(len(new_orders.index))} reduced orders in sys_graph.")
        
    if len(new_orders.index): self.og_orders = new_orders.copy()

    if self.lot_streaming_from_S_bounds_flag:
        previous_len = len(self.og_orders.index)
        self.og_orders = lot_streaming_from_S_bounds(self, self.og_orders)
        if previous_len != len(self.og_orders.index):
            self.warn(f"Initial batching orders from {previous_len}->{aux.highlight(len(self.og_orders.index))}.")

def lot_streaming_from_S_bounds(self, orders):
    new_orders = pd.DataFrame()
    for order_id, order in orders.iterrows():
        product = order['product']
        if product in self.P2S_bounds.keys():
            bounds = self.P2S_bounds[product]
            curr_capacity = int(math.floor(bounds[0]*0.9))
            if curr_capacity < order['quantity']:
                ordered_q = order['quantity']
                # 1st order with the same id.
                new_order = order.copy()
                new_order['quantity'] = curr_capacity
                new_order.name = order_id
                new_orders = pd.concat([new_orders, new_order.to_frame().T])
                ordered_q -= curr_capacity
                # New batched orders.
                while curr_capacity < ordered_q:
                    new_order = order.copy()
                    new_order['quantity'] = curr_capacity
                    new_order.name = max(list(self.og_orders.index)+list(new_orders.index))+1
                    new_orders = pd.concat([new_orders, new_order.to_frame().T])
                    ordered_q -= curr_capacity
                # Last order with the remaining quantity.
                new_order = order.copy()
                new_order['quantity'] = ordered_q
                new_order.name = max(list(self.og_orders.index)+list(new_orders.index))+1
                new_orders = pd.concat([new_orders, new_order.to_frame().T])
            else:
                new_orders = pd.concat([new_orders, order.to_frame().T])
        else:
            self.problem_found(f"lot_streaming_from_S_bounds: No bounds for O{order_id} w/ {product}?")

    return new_orders

def suite_Ts2jobs(self):  # Save orders according best suiting Ts.
    self.Oids_per_Ts = []
    self.Tss_4_jobs = []
    orders = self.og_orders.copy()
    not_allocated = set(orders.index)
    for Ts in self.Tss:
        allocated = []
        full_allocated = []
        for order_id, order in orders.iterrows():
            product = order['product']
            phases = aux.get_phases(self.formulas[product])
            ss = []
            for phase_indx, phase in enumerate(phases):
                if phase[0] not in [self.pick_up_process, self.remove_process]:
                    speeds = list(self.og_lines[(self.og_lines['process'] == phase[0]) & (0 < self.og_lines['speed'])]['speed'])
                    if len(speeds):
                        ss.append(math.floor(min(speeds)*Ts/self.Ts))
                    else:
                        self.problem_found(f"organize_orders: no lines for product={product} & process={phase[0]}.")
            
            feasible = True
            for s in ss:
                if order['quantity'] < s:
                    if Ts != self.Tss[-1]:
                        feasible = False
                        # print(f"Ts={Ts} NOT feasible for order {order_id} (Q_o={order['quantity']} < speed={s})")
                        break
            
            if feasible:
                allocated.append(order_id)
                full_allocated.append(order_id)
                orders = orders.drop(order_id)
                if len(allocated) == self.n_orders_chained:
                    self.Oids_per_Ts.append(allocated)
                    self.Tss_4_jobs.append(Ts)
                    allocated = []
        
        if len(allocated): 
            self.Oids_per_Ts.append(allocated)
            self.Tss_4_jobs.append(Ts)

        print(aux.highlight(f"speeds({Ts}) < Q_o: {full_allocated}"))
    
        not_allocated -= set(full_allocated)
    
    if len(not_allocated): self.warn(f"{not_allocated} =? {orders.index}")

    # Optional reversed order of the whole tier sequence (small jobs first). Only for the adaptive mode: the
    # fixed-Ts retry (automatic_mode 5) also reads Tss_4_jobs and must keep the default order.
    if getattr(self, 'adaptive_order', 'coarse_first') == 'fine_first' and self.automatic_mode == 6:
        self.Oids_per_Ts.reverse()
        self.Tss_4_jobs.reverse()
        self.warn(f"adaptive_order=fine_first: groups run from Ts={self.Tss_4_jobs[0] if self.Tss_4_jobs else None} "
                  f"to Ts={self.Tss_4_jobs[-1] if self.Tss_4_jobs else None} (switches fine -> coarse).")

