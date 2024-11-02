from fvcore.common.config import CfgNode


_C = CfgNode()


_C.RUN_NAME = None
_C.RANDOM_SEED = 42
_C.RESUME = None


# model configurations
_C.MODEL = CfgNode()


# data configurations
_C.DATA = CfgNode()
_C.DATA.NAME = "SomethingCompositionVideoDataset"
_C.DATA.PATH = "/data/Sth-Comp/frames"
_C.DATA.NUM_FRAMES = 8


# train configurations
_C.TRAIN = CfgNode()
_C.TRAIN.BATCH_SIZE = 64
_C.TRAIN.LR = 2e-4
_C.TRAIN.EPOCHS = 50
_C.TRAIN.WARMUP_EPOCHS = 3
_C.TRAIN.NUM_WORKERS = 4
_C.TRAIN.PIN_MEMORY = True
_C.TRAIN.OPTIMZER = "adam"
_C.TRAIN.WEIGHT_DECAY = 1e-4
_C.TRAIN.EVAL_FREQ = 5
_C.TRAIN.CKPT_FREQ = 5
_C.TRAIN.SAVE_DIR = "/root"


# eval configurations
_C.EVAL = CfgNode()
_C.EVAL.NUM_WORKERS = 4
_C.EVAL.PIN_MEMORY = True


def get_cfg():
    return _C.clone()
