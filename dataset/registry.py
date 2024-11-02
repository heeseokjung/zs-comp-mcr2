from fvcore.common.registry import Registry
from dataset.sth_comp import SomethingCompositionVideoDataset


DATASET_REGISTRY = Registry("DATASET")
DATASET_REGISTRY.register(SomethingCompositionVideoDataset)