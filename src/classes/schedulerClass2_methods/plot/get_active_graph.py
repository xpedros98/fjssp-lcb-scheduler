import networkx as nx

def get_active_graph(self, fig, ax):  # Get the graphs of the layouts for each product.
    index = self.showing_index
    max_width = self.plt_width
    max_height = self.plt_height
    self_lines = self.pop['lines'][index]
    G = self.pop['Gs'][index]
    activity = self.pop['activity'][index]
    active_nodes = set().union(*activity.values())
    print(f"Active nodes: {active_nodes}")
    subG = G.graph.subgraph(list(active_nodes))
    for node in active_nodes:
        products = [product for product in activity.keys() if node in activity[product]]
        try:
            nx.draw_networkx_nodes(subG, G.pos, ax=ax, nodelist=[node],
                                node_shape=self.shapes[1] if 'S' in node else self.shapes[0], alpha=0.75 if len(products) == 1 else 0.25, node_color=self.P2color[products[0]] if len(products) == 1 else (0.4,0.2,0.1))  #G_colors[enum])
        except nx.exception.NetworkXError as ne:
            print(ne)
            pass
    nx.draw_networkx_edges(subG, G.pos, ax=ax, alpha=0.8)
    nx.draw_networkx_labels(subG, G.pos, ax=ax)

    # Draw and load the interactive graph.
    # plot_network(subG, transfer_G_layout, ax=ax, node_style=use_attributes(), edge_style=use_attributes()).set_picker(100)

    # Link interactive callback.
    fig.canvas.mpl_connect('button_press_event', self.click_callback)
    fig.canvas.draw()

    return ax
