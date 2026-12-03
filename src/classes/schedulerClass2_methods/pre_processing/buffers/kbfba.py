from ortools.sat.python import cp_model
import collections
from colorama import Fore, Style
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from src import auxiliar as aux
from src.classes.schedulerClass2_methods.cp.do_feedback import do_feedback

def kbfba(self):  # KNAPSACK-BASED FINAL BUFFERS ALLOCATION
    feedback = cp_model.UNKNOWN
    while not (feedback in [cp_model.OPTIMAL, cp_model.FEASIBLE]) and self.time_in_buffer < 999999999:
        model = cp_model.CpModel()
        obj = 0
        n_bins = int((self.timespan/2)*self.Ts / self.time_in_buffer)  # The possible time window to allocate the orders is reduced to the half.

        A = []  # k,s,p
        for k in range(n_bins):
            A.append(collections.defaultdict(list))
            for store_indx in set(aux.get_all_dict_values(self.og_P2final_stores)):
                store = self.stores[store_indx]
                curr_sum = 0
                for product in store.products:
                    curr_bool = model.NewBoolVar(f"b_S{store_indx}-{product}-{k}")
                    curr_int = model.NewIntVar(0, 1, f"i_S{store_indx}-{product}-{k}")
                    model.Add(curr_int == 0).OnlyEnforceIf(curr_bool.Not())
                    model.Add(curr_int == 1).OnlyEnforceIf(curr_bool)
                    A[-1][store_indx].append(curr_bool)
                    curr_sum += curr_int
                model.Add(curr_sum <= 1)  # 1 P x S x k

        # aux.timed_print('1')

        B = []  # k,o,s
        C = []  # k,s: q
        betas = {}
        ks = {}
        orders_q = collections.defaultdict(list)
        for k in range(n_bins):
            k_bool = model.NewBoolVar(f"b{k}")
            ks[k] = k_bool
            t = self.timespan/2 + (k+1)*self.time_in_buffer/self.Ts  # bins over the second half of the horizon [slots]
            C.append(collections.defaultdict(list))
            B.append({})
            for order_id, order in self.og_orders.iterrows():
                B[k][order_id] = []
                for store_indx in self.og_P2final_stores[order['product']]:
                    if order['request'] <= t < order['delivery']:
                        if store_indx not in betas.keys():
                            beta = model.NewBoolVar(f"b_S{store_indx}")
                            betas[store_indx] = beta

                        store = self.stores[store_indx]
                        x = model.NewBoolVar(f"b_O{order_id}-S{store_indx}-{k}")
                        curr_int = model.NewIntVar(0, 1, f"i_O{order_id}-S{store_indx}-{k}")
                        model.Add(curr_int == 0).OnlyEnforceIf(x.Not())
                        model.Add(curr_int == 1).OnlyEnforceIf(x)
                        B[k][order_id].append(curr_int)

                        q = model.NewIntVar(0, order['quantity'], f"q_O{order_id}-S{store_indx}-{k}")
                        model.Add(q == 0).OnlyEnforceIf(x.Not())
                        model.Add(q == 0).OnlyEnforceIf(A[k][store_indx][store.products.index(order['product'])].Not())
                        model.Add(q == 0).OnlyEnforceIf(k_bool.Not())
                        model.Add(q == order['quantity']).OnlyEnforceIf([x, A[k][store_indx][store.products.index(order['product'])], k_bool])
                        orders_q[order_id].append(q)

                        C[k][store_indx].append(q)
                    else:
                        B[k][order_id].append(0)
                        orders_q[order_id].append(0)
                        C[k][store_indx].append(0)

        # Set orders requirements.
        for order_id, order in self.og_orders.iterrows():
            model.Add(sum([B[k][order_id][s] for k in range(n_bins) for s in range(len((self.og_P2final_stores[order['product']])))]) == 1)  # 1 S x O for all k
            model.Add(sum(orders_q[order_id]) == order['quantity'])

        for store_indx in betas.keys():
            beta = betas[store_indx]
            store = self.stores[store_indx]
            for k in range(n_bins):  # capacity per slot: a buffer can be reused in different slots
                model.Add(sum(C[k][store_indx]) <= store.max * beta)
            model.Add(sum(sum(C[k][store_indx]) for k in range(n_bins)) >= beta)  # used <=> receives an allocation
            obj += self.kbfba_w_B * beta
        obj += self.kbfba_w_W * sum(ks.values())
        model.Minimize(obj)

        self.solver = cp_model.CpSolver()
        self.solver.parameters.num_search_workers = self.workers_num
        if getattr(self, 'random_seed', None) is not None:  # reproducible sub-solver
            self.solver.parameters.random_seed = int(self.random_seed)
        # self.solver.parameters.log_search_progress = True

        # Set a timeout for the solver, or warns if deactivated.
        if 0 < self.solver_timeout_s:
            self.solver.parameters.max_time_in_seconds = int(self.solver_timeout_s)
            print(Fore.LIGHTYELLOW_EX + f" Timeout: {aux.time_corrector(self.solver_timeout_s)}" + Style.RESET_ALL,
                end='')
        else:
            print(Fore.YELLOW + ' WARNING: timeout deactivated!' + Style.RESET_ALL, end='')

        # Solve the model and do feedback.
        feedback = self.solver.Solve(model)
        do_feedback(self, feedback)

        # Do feedback if the solution is feasible.
        if feedback in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            n_stores = self.solver.Value(obj)
            print(f"\nOBJ (#stores+mkspn) = {aux.highlight(n_stores)}\n")

            for k in range(n_bins):
                print((Fore.GREEN if self.solver.Value(ks[k]) else Fore.RED) + f"k={k}/{len(ks.keys())}(=?{n_bins}) [{(k+1)*self.time_in_buffer}, {(k+2)*self.time_in_buffer}) / {self.timespan*self.Ts}" + Style.RESET_ALL)
            print()

            S2y = {}
            y = 0
            for store_indx in betas.keys():
                store = self.stores[store_indx]
                beta = self.solver.Value(betas[store_indx])
                q = self.solver.Value(sum([sum(C[k][store_indx]) for k in range(n_bins)]))
                if beta and q:
                    # print(f"S{store_indx}: {q}")
                    S2y[store_indx] = y
                    y += 1
                elif (not beta and q) or (beta and not q):
                    self.problem_found(f"allocation: S{store_indx}: {beta}: {q}/{store.max}")

            # Create a plot for the stores' evolution monitoring.
            fig = plt.figure()
            width = 0.8*self.time_in_buffer
            height = 0.9

            ax0 = fig.add_subplot(121)
            ax0.set_title(f'Jobs Allocation in Buffer Over Time (Ts={aux.time_corrector(self.time_in_buffer)})')
            ax0.set_xlabel('Time slots')
            ax0.set_ylabel('Buffers')

            ax2 = fig.add_subplot(222, projection='3d')
            ax2.set_title('Orders 2 Buffers')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Jobs')
            ax2.set_zlabel('Buffers')

            ax3 = fig.add_subplot(224, projection='3d')
            ax3.set_title('Products 2 Buffers')
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Products')
            ax3.set_zlabel('Buffers')
            
            for k in range(n_bins):
                t = k*self.time_in_buffer
                drawn_stores = []
                S2y2 = {}
                some_store = False
                for order_id, order in self.og_orders.iterrows():
                    if order['request']*self.Ts <= t < order['delivery']*self.Ts:
                        for s, store_indx in enumerate(self.og_P2final_stores[order['product']]):
                            store = self.stores[store_indx]
                            P_indx = store.products.index(order['product'])
                            ax2.plot([0, n_bins*self.time_in_buffer], [order_id, order_id], [store_indx, store_indx], alpha=0.05, c='y')
                            ax3.plot([0, n_bins*self.time_in_buffer], [P_indx, P_indx], [store_indx, store_indx], alpha=0.05, c='m')

                            q = self.solver.Value(sum(C[k][store_indx]))
                            if q and store_indx not in drawn_stores:
                                color = Fore.GREEN if q <= store.max else Fore.RED
                                print(f"{color}S{store_indx}: {q}/{store.max}{Style.RESET_ALL}")
                                drawn_stores.append(store_indx)
                                S2y2[store_indx] = 0
                                for p, product in enumerate(store.products):
                                    if self.solver.Value(A[k][store_indx][p]): break
                                # ax0.text(t, S2y[store_indx] + height, f"S{store_indx}: {q}")
                                ax0.plot([t, t, t+width, t+width], [S2y[store_indx]+height, S2y[store_indx], S2y[store_indx], S2y[store_indx]+height], alpha=0.2, color=self.P2color[product])
                                ax0.plot([t, t, t+width, t+width], [S2y[store_indx]+height, S2y[store_indx], S2y[store_indx], S2y[store_indx]+height], alpha=0.2, color=self.P2color[product])

                            O_alloc = self.solver.Value(B[k][order_id][s])
                            B[k][order_id][s] = O_alloc
                            P_alloc = self.solver.Value(A[k][store_indx][P_indx])
                            A[k][store_indx][P_indx] = P_alloc
                            if O_alloc and P_alloc:
                                h = order['quantity']/store.max*height
                                ax0.add_patch(patches.Rectangle((t, S2y[store_indx]+S2y2[store_indx]), width, h, alpha=0.5, facecolor=self.P2color[order['product']], edgecolor='k'))
                                # ax0.text(t+width/4, S2y[store_indx]+S2y2[store_indx]+h/2, f"J{order_id}: {order['quantity']}")
                                S2y2[store_indx] += h

                                ax2.scatter(t, order_id, store_indx, c='g', alpha=0.5)
                                ax3.scatter(t, P_indx, store_indx, c='c', alpha=0.5)

            ax0.set_xticks([k * self.time_in_buffer + width / 2 for k in range(n_bins)])
            ax0.set_xticklabels([aux.time_corrector((self.timespan/2)*self.Ts + k*self.time_in_buffer) for k in range(n_bins)])
            ax0.set_yticks([y for _, y in S2y.items()])
            ax0.set_yticklabels([f"B{store_indx}" for store_indx, _ in S2y.items()])

            # Gated so headless/batch runs (e.g. the experiment sweeps) don't block on a
            # TkAgg window; set self.kbfba_plot_flag = True for interactive monitoring.
            if getattr(self, 'kbfba_plot_flag', False):
                plt.show()
            else:
                plt.close(fig)
            
            self.O2S_sol = {}
            for k in range(n_bins):
                t = min(self.timespan*self.Ts, self.timespan/2*self.Ts + (k+1)*self.time_in_buffer)
                drawn_stores = []
                some_store = False
                for order_id, order in self.og_orders.iterrows():
                    if order['request']*self.Ts <= t < order['delivery']*self.Ts:
                        for s, store_indx in enumerate(self.og_P2final_stores[order['product']]):
                            store = self.stores[store_indx]
                            P_indx = store.products.index(order['product'])
                            q = self.solver.Value(sum(C[k][store_indx]))
                            if q and store_indx not in drawn_stores:
                                color = Fore.GREEN if q <= store.max else Fore.RED
                                print(f"{color}S{store_indx}: {q}/{store.max}{Style.RESET_ALL}")
                                drawn_stores.append(store_indx)
                                for p, product in enumerate(store.products):
                                    if self.solver.Value(A[k][store_indx][p]): break
                                some_store = True

                            O_alloc = self.solver.Value(B[k][order_id][s])
                            B[k][order_id][s] = O_alloc
                            P_alloc = self.solver.Value(A[k][store_indx][P_indx])
                            A[k][store_indx][P_indx] = P_alloc
                            if O_alloc and P_alloc:
                                print(f"O{order_id} in S{store_indx} at k={k}={aux.time_corrector(t)}/{aux.time_corrector(self.timespan*self.Ts)}")
                                self.O2S_sol[order_id] = (self.og_P2final_stores[self.og_orders.loc[order_id]['product']][s], t)

                        # Validation.
                        if not k:
                            n = sum([self.solver.Value(B[k2][order_id][s2]) for k2 in range(n_bins) for s2 in range(len(self.og_P2final_stores[order['product']]))])
                            if n != 1:
                                self.problem_found(f"allocation: O{order_id} is allocated to {n} stores.")
                
                if some_store: print()

        else:
            self.time_in_buffer += self.time_in_buffer
            aux.timed_print(Fore.RED + f'Trying again with {self.time_in_buffer}.' + Style.RESET_ALL)
    
    
    self.O2P_sol = collections.defaultdict(list)
    for order_id, order in self.og_orders.iterrows():
        for path_id, path_row in self.paths[self.paths['product'] == order['product']].iterrows():
            path = path_row['path'].split(self.separator)
            initial_store_indx = int(path[0].split('S')[1])
            initial_store = self.stores[initial_store_indx]
            if path[-2] == f"S{self.O2S_sol[order_id][0]}" and initial_store.initial_stock:
                self.O2P_sol[order_id].append(path_id)

    # print(f"{len(aux.get_x_dict_values(self.O2P_sol))}: {self.O2P_sol}")
    # print(aux.highlight(self.O2S_sol))
