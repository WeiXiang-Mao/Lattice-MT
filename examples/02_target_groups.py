"""Inspect the frozen preprocessing for each target group size."""

from pathlib import Path

from lattice_mt import resolve_recipe


for group_size in (1, 2, 4, 8, "all"):
    recipe = resolve_recipe(group_size)
    filename = Path(recipe["checkpoint"]["path"]).name
    print(recipe["group"], recipe["second_id"], filename)
