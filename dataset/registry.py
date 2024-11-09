from fvcore.common.registry import Registry
# from dataset.sth_comp import SomethingCompositionVideoDataset
from dataset.cater import CaterDataset
from dataset.cater_cg import CaterCG1Dataset


# DATASET_REGISTRY = Registry("DATASET")
# DATASET_REGISTRY.register(SomethingCompositionVideoDataset)
DATASET_REGISTRY = Registry("DATASET")
DATASET_REGISTRY.register(CaterDataset)
DATASET_REGISTRY.register(CaterCG1Dataset)