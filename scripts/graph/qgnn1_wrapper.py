"""
Wrapper for exact QGNN1 to work with PyTorch Geometric DataLoader

This wraps the exact QGNN1 (with Classifier base class) to be compatible
with PyTorch Geometric's batched data format.
"""

import torch
from QGNN1 import QGNN1 as QGNN1_Original


class QGNN1Wrapper(torch.nn.Module):
    """
    Wrapper around exact QGNN1 for PyTorch Geometric compatibility.
    The exact QGNN1 code is preserved - this just adapts the interface.
    """
    
    def __init__(self, device="cpu", hpars={}):
        super(QGNN1Wrapper, self).__init__()
        # Use exact QGNN1 with guided=False
        hpars_with_guided = hpars.copy()
        hpars_with_guided["guided"] = False
        self.qgnn1 = QGNN1_Original(device=device, hpars=hpars_with_guided)
    
    def forward(self, data):
        """PyTorch Geometric compatible forward"""
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        # Handle None edge_attr (needed for PROTEINS)
        if edge_attr is None:
            edge_attr = torch.ones(edge_index.shape[1], device=edge_index.device)
        
        # Call exact QGNN1 classifier method
        output = self.qgnn1.classifier(x, edge_index, edge_attr, batch)
        
        # Ensure output is on the same device as input and float32 for BCE loss compatibility
        output = output.to(x.device).float()
        return output
    
    def summary(self):
        """Forward to QGNN1 summary"""
        print("=" * 60)
        self.qgnn1.classifier_network_summary()
        print(f"Number of qubits: {self.qgnn1.hp_QGNN1['n_qubits']}")
        print(f"Number of layers: {self.qgnn1.num_layers}")
        print(f"Differentiation method: {self.qgnn1.diff_method}")
        print("=" * 60)
    
    @property
    def hp_QGNN1(self):
        return self.qgnn1.hp_QGNN1
    
    @property
    def num_layers(self):
        return self.qgnn1.num_layers
    
    @property
    def diff_method(self):
        return self.qgnn1.diff_method
