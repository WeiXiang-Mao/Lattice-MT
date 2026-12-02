"""Frozen target-group recipes and verified checkpoint locations."""

import hashlib
import json
from numbers import Integral
from pathlib import Path


DEFAULT_HUB_REPO = "hachure-ai/Lattice-MT"
DEFAULT_HUB_REVISION = "main"


def resolve_recipe(group_size=8):
    """Return an independent copy of the target-group configuration."""
    if group_size != "all" and (
        isinstance(group_size, bool)
        or not isinstance(group_size, Integral)
        or group_size not in (1, 2, 4, 8)
    ):
        raise ValueError("group_size must be 1, 2, 4, 8 or 'all'")
    catalog = json.loads(Path(__file__).with_name("recipes.json").read_bytes())
    group = f"g{group_size}"
    return {
        "model": catalog["model"],
        "group": group,
        "checkpoint": catalog["checkpoint"],
        "common": catalog["common"],
        **catalog["groups"][group],
    }


def load_checkpoint_path(recipe, *, model_path=None, repo_id=None, revision=None):
    """Resolve and verify a local or Hub checkpoint before loading it."""
    filename = Path(recipe["checkpoint"]["path"]).name
    expected_sha256 = recipe["checkpoint"]["sha256"]
    if model_path is None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

        if repo_id is None:
            repo_id = DEFAULT_HUB_REPO
        if revision is None:
            if repo_id != DEFAULT_HUB_REPO:
                raise ValueError("Set both repo_id and revision for a custom Hub repository.")
            revision = DEFAULT_HUB_REVISION
        try:
            try:
                manifest_path = hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision)
            except EntryNotFoundError:
                # Older mirrors and offline caches may only have the weights.
                pass
            else:
                try:
                    manifest = json.loads(Path(manifest_path).read_bytes())
                except (UnicodeError, json.JSONDecodeError) as error:
                    raise ValueError(f"Invalid config.json in {repo_id} at {revision}.") from error
                if not isinstance(manifest, dict) or manifest.get("checkpoint") != {
                    "filename": filename,
                    "sha256": expected_sha256,
                }:
                    raise ValueError(f"config.json in {repo_id} at {revision} does not match the expected checkpoint.")
            model_path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
            raise FileNotFoundError(
                f"Could not retrieve {filename} from {repo_id} at {revision}. "
                "Pass model_path to use a local checkpoint."
            ) from error
    elif repo_id is not None or revision is not None:
        raise ValueError("Pass either model_path or repo_id and revision.")

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path.name}. Expected the weights for {recipe['model']}.")
    return path
