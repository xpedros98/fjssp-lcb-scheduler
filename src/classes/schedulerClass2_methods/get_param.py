def get_param(self, param_name, default_value):
    if self.parametrization_data and param_name in self.parametrization_data.keys():
        return self.parametrization_data[param_name]
    else:
        return default_value