import math
from colorama import Back, Style

def compute_optimal_speeds(self, path_id, order_id):
    path_row = self.paths.loc[path_id]
    order = self.og_orders.loc[order_id]
    product = order['product']
    q = order['quantity']
    # Reverse the paths for backward computation
    reversed_lines_path = path_row['lines_path'].split(self.separator)
    reversed_lines_path.reverse()
    reversed_stores_path = path_row['stores_path'].split(self.separator)
    reversed_stores_path.reverse()
    
    speeds = []
    ds = []
    
    for i, line_indx_str in enumerate(reversed_lines_path):
        line = self.og_lines.loc[int(line_indx_str)]
        in_store = self.stores[int(reversed_stores_path[i])]
        out_store = self.stores[int(reversed_stores_path[i-1])] if 0 <= i-1 else None
        
        # Calculate maximum speed based on line and store constraints
        max_speed = min(line['speed'], in_store.max, out_store.max if out_store is not None else in_store.max)
        
        # Define speed based on previous computations
        next_q = max(speeds[-1]*ds[-1], q) if len(speeds) else q
        
        if next_q <= max_speed:
            speed = next_q
        else:
            min_d = math.ceil(next_q/max_speed)
            speed = int(math.ceil(next_q/min_d))
        
        d = int(math.ceil(next_q/speed))
        speeds.append(speed)
        ds.append(d)
        
        # Check bounds and warn if necessary
        if self.P2S_bounds[product][0] < d*speed:
            self.warn(Back.RED + f"Order {order_id} with {product} and {d*speed} is out of S bounds: {self.P2S_bounds[product][0]}" + Style.RESET_ALL)

    # Reverse results back to original order
    speeds.reverse()
    ds.reverse()
    
    return speeds, ds