"""Train the joint model on unaugmented RGBA and mask pairs."""

from .transfont import COMMON, INFER, TRAIN as JOINT_TRAIN

TRAIN = {
    **JOINT_TRAIN,
    "compose_num_patches_min": 1,
    "compose_num_patches_max": 1,
    "disable_patch_transform": True,
}


def training_data(environment):
    return environment.get("TRANSFONT_NO_ENGINE_DATA")
