class StoreClass:
    def __init__(self, id, name, products, initial_product, initial_stock, max, max_del):
        self.id = id
        self.name = name
        self.products = products
        self.initial_product = initial_product
        self.initial_stock = initial_stock
        self.max = max
        self.in_tasks = []
        self.out_tasks = []
        self.buff_sequence = [initial_stock]
        self.P_sequence = [[initial_product]]
        self.winner = -1