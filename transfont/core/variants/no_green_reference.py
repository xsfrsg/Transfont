"""Blank the green composite quadrant of the material guide."""

from .transfont import INFER, TRAIN, COMMON as JOINT

COMMON = {**JOINT, "ref_guide_mode": "no_green", "ref_quad_view": True}
