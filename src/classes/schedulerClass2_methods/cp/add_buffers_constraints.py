from src.classes.schedulerClass2_methods.cp.buffer_dynamics import add_buffer_dynamics


def add_buffers_constraints(self):  # Buffer layer of the monolithic model (Method 2; first group of Method 3).
    add_buffer_dynamics(self)
