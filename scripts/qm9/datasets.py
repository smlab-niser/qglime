from typing import Optional, Callable, List

import torch
from torch_geometric.datasets import QM9
from torch_geometric.data import InMemoryDataset
from torch_geometric.data import Data


class QM9Binary(InMemoryDataset):
    """
    A binary classification version of the QM9 dataset for Quantum Graph Neural Networks Explainability (QGxAI).

    This dataset converts the first target variable of QM9 into a binary classification
    problem by thresholding at the mean value.

    Args:
        root (str): Root directory where the dataset should be saved.
        transform (callable, optional): A function/transform that takes in a Data object
            and returns a transformed version.
        pre_transform (callable, optional): A function/transform that takes in a Data object
            and returns a transformed version. Applied before saving to disk.
        pre_filter (callable, optional): A function that takes in a Data object and
            returns a boolean value, indicating whether the data object should be included.

    """

    def __init__(
        self,
        root: str = "./QM9_qgxai",
        min_nodes: int = 3,
        max_nodes: int = 10,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        pre_filter: Optional[Callable] = None,
        force_reload: bool = False,
    ) -> None:
        self.min_nodes = min_nodes
        self.max_nodes = max_nodes
        self.force_reload = force_reload
        super().__init__(root, transform, pre_transform, pre_filter, force_reload)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self) -> List[str]:
        """Names of raw files in the dataset."""
        return ["raw"]

    @property
    def processed_file_names(self) -> List[str]:
        """Names of processed files to be saved."""
        return ["data.pt"]

    def download(self) -> None:
        """Downloads the raw QM9 dataset."""
        QM9(self.raw_dir)

    def process(self) -> None:
        """
        Processes the raw QM9 dataset into binary classification format.

        Converts the first target variable (mu - dipole moment) into binary labels
        based on whether the value is above or below the mean.

        """
        # Load the original QM9 dataset
        dataset = QM9(
            root=self.raw_dir,
            pre_filter=lambda data: data.num_nodes >= self.min_nodes
            and data.num_nodes <= self.max_nodes,
            force_reload=self.force_reload,
        )
        data_list: List[Data] = []

        # Calculate mean for binarization (using pre-computed ys from other cells)
        idx: int = 0  # target index to use (mu - dipole moment)
        ys = torch.stack([data.y[0] for data in dataset])
        mean_value: float = ys[:, idx].mean().item()

        for data in dataset:
            # Binarize the target based on mean
            binary_target: int = 1 if data.y[:, idx] > mean_value else 0
            data.y = torch.tensor([binary_target], dtype=torch.float)
            data_list.append(data)

        # Apply pre-filtering and pre-transformation if specified
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # Save processed data
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


if __name__ == "__main__":
    from scripts.node.base import DATA_ROOT

    # Create and save the binary dataset
    ds_binary = QM9Binary(
        root=DATA_ROOT / "QM9_qgxai",
    )

    # Print dataset statistics
    print(f"Dataset: {ds_binary}:")
    print(f"  Number of graphs: {len(ds_binary)}")
    print(f"  Number of features: {ds_binary.num_features}")
    print(f"  Number of classes: {ds_binary.num_classes}")
    print(f"  {ds_binary[0]=}")
    print(f"  {ds_binary[0].x=}")
    print(f"  {ds_binary[0].y=}")
    ds_0 = [data for data in ds_binary if data.y.item() == 0]
    ds_1 = [data for data in ds_binary if data.y.item() == 1]
    print(f"  {len(ds_0)=}")
    print(f"  {len(ds_1)=}")
