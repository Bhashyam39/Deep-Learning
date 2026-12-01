"""Model definitions for the thermal interpolation benchmark."""
from .coordinate import ThermalMLP
from .st_gnn import SpatiotemporalGNN


NEURAL_MODELS = {"MLP": ThermalMLP, "PINN": ThermalMLP, "ST-GNN": SpatiotemporalGNN}
MODELS = ("Mean", "Ridge", "MLP", "PINN", "Graph-IDW", "ST-GNN")
GRAPH_MODELS = {"Graph-IDW", "ST-GNN"}
