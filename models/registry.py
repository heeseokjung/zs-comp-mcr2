from fvcore.common.registry import Registry
from models.st_mcr2 import STMCR2
from models.c2c import C2C


MODEL_REGISTRY = Registry("MODEL")
MODEL_REGISTRY.register(C2C)