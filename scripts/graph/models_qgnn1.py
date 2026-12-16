"""
QGNN1 Model - Exact copy from GGC_4_QGNNs project

Source: QGNNBench, classifier_models/quantum/QGNN1.py
This is the EXACT implementation, adapted to work standalone without the Classifier base class.
"""

import torch
import torch.nn as nn
import pennylane as qml
from pennylane import numpy as np


# =====================================================
# Variational Forms (Exact copy from variational_forms.py)
# =====================================================

def perm_equivariant_embedding(x, edge_index, edge_weight, betas, gammas):

    n_nodes = x.shape[0]
    n_layers = len(betas) # infer the number of layers from the parameters
    # initialise in the plus state
    for i in range(n_nodes):
        qml.Hadamard(i)

    node_features_mean = x.mean(axis=1)

    for l in range(n_layers):
        for i in range(edge_index.shape[1]):
            # assuming undirected graph
            if edge_index[0,i] < edge_index[1,i]:
                qml.IsingZZ(2*gammas[l]*edge_weight[i], wires=[edge_index[0,i].item(),edge_index[1,i].item()])

        for i in range(n_nodes):
            qml.RX(betas[l]*node_features_mean[i], wires=i)


# =====================================================
# Utility Functions (Exact copy from util.py)
# =====================================================

def transform_data_for_guided_quantum_classifier(x, edge_index, edge_attr, batch):

    num_graphs = batch.max().item()+1

    batch_x = []
    batch_edge_index = []
    batch_edge_weight = []

    for graph_idx in range(num_graphs):

        # Get nodes belonging to the current graph
        node_mask = (batch==graph_idx)
        node_indices = torch.where(node_mask)[0].tolist()
        node_features = x[node_mask]
        edge_mask = (batch[edge_index[0]]==graph_idx)
        edges = edge_index[:,edge_mask]
        # Handle None edge_attr (not in original but needed for PROTEINS)
        if edge_attr is None:
            edge_weights = torch.ones(edges.shape[1])
        else:
            edge_weights = edge_attr[edge_mask]
        if edges.numel() > 0:
            min_id = torch.min(edges)
            edges -= min_id
        batch_x.append(node_features)
        batch_edge_index.append(edges)
        batch_edge_weight.append(edge_weights)

    return batch_x, batch_edge_index, batch_edge_weight


# =====================================================
# QGNN1 Model (Exact implementation)
# =====================================================

class QGNN1(nn.Module):
    """
    EXACT QGNN1 implementation from GGC_4_QGNNs project.
    Adapted to work standalone (nn.Module instead of Classifier base class).
    """
    
    def __init__(self, device="cpu", hpars={}):
        super(QGNN1, self).__init__()
        
        # Exact hyperparameters from original
        self.hp_QGNN1 = {
            "classifier_type": "QGNN",
            "num_layers": 2,
            "ideal_dev": "default.qubit",
            "n_qubits": 10,
            "diff_method": "best"
        }

        self.hp_QGNN1.update((k, hpars[k]) for k in self.hp_QGNN1.keys() & hpars.keys())

        self.classifier_type = self.hp_QGNN1["classifier_type"]
        self.num_layers = self.hp_QGNN1["num_layers"]
        self.diff_method = self.hp_QGNN1["diff_method"]
        self.device_str = device
        
        # Exact quantum device setup
        self.qdevice = qml.device(self.hp_QGNN1["ideal_dev"], wires=self.hp_QGNN1["n_qubits"])
        self.circuit = qml.qnode(self.qdevice, diff_method=self.diff_method, interface="torch")(self.quantum_circuit)
        
        # Exact parameter initialization
        self.gammas = torch.nn.Parameter(0.01*torch.randn(self.num_layers), requires_grad=True)
        self.betas = torch.nn.Parameter(0.01*torch.randn(self.num_layers), requires_grad=True)
        
    
    def quantum_circuit(self, x, edge_index, edge_weight, betas, gammas):
        """
        Circuit that uses the permutation equivariant embedding
        """
        perm_equivariant_embedding(x, edge_index, edge_weight, betas, gammas)
        
        observable = qml.PauliX(0)
        return qml.expval(observable)


    def classifier(self, x, edge_index, edge_weight, batch):
        """
        Forward pass through the classifier
        @latent_x :: torch tensor
        @latent_edge :: torch tensor
        @latent_edge_weight :: torch tensor
        @batch :: torch tensor
        """
        x, edge_index, edge_weight = transform_data_for_guided_quantum_classifier(x, edge_index, edge_weight, batch)
    
        class_output = []

        for i in range(len(x)):
            class_output.append(self.circuit(x[i], edge_index[i], edge_weight[i], self.betas, self.gammas))
        class_output = torch.stack(class_output)
        class_output = (class_output+1)/2
        # Ensure float32 for compatibility
        class_output = class_output.float()
        return class_output
    
    
    def forward(self, data):
        """
        PyTorch Geometric compatible forward pass.
        Calls the exact classifier method from original implementation.
        """
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        return self.classifier(x, edge_index, edge_attr, batch)
    
    
    def classifier_network_summary(self):
        """Exact summary method from original"""
        print("QGNN1 classifier summary:")
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'Total number of trainable parameters: {total_params}')
    
    
    def summary(self):
        """Alias for classifier_network_summary"""
        print("=" * 60)
        self.classifier_network_summary()
        print(f"Number of qubits: {self.hp_QGNN1['n_qubits']}")
        print(f"Number of layers: {self.num_layers}")
        print(f"Differentiation method: {self.diff_method}")
        print("=" * 60)
