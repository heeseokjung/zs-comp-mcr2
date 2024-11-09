from fvcore.common.registry import Registry
from models.st_mcr2 import STMCR2
from models.c2c import C2C
from models.c2c_cg import C2C_CG_AA
from models.c2c_baseline import C2CBASE


MODEL_REGISTRY = Registry("MODEL")
MODEL_REGISTRY.register(C2C)
MODEL_REGISTRY.register(C2C_CG_AA)
MODEL_REGISTRY.register(C2CBASE)


