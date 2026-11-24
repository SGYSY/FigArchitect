"""Isolated, source-bound native harness ablations.

The historical runtime remains immutable. Importing this package does not create
a harness, access a credential, or call a model.
"""

VARIANTS = ("full", "no_hierarchy", "no_local_model_repair")
