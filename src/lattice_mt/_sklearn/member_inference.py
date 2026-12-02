"""Full-context member execution with private, exception-safe inference caches."""
import math

import numpy as np
import torch

from lattice_mt._model.inference_config import InferenceConfig
from .inference_inputs import host_outputs


def predict_member(estimator, query, order, codes, *, query_chunk_size=256,
                   support_chunk_size=256, max_batch_cells=262144):
    """Return predictions and quantiles in logical target order.

    ``query`` has already undergone this member's train-fitted preprocessing.
    IDs are generated over all logical targets by the caller, then selected here.
    Only query chunks inside this call may share a cache.
    """
    e, model = estimator, estimator.model_
    if getattr(model, "_multi_output_cache_busy", False):
        raise RuntimeError("Concurrent inference on one estimator is not supported")
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("Inference requires an eval-mode FP32 model")
    if next(model.parameters()).device != e.device_:
        raise ValueError("Model and support devices differ")
    if not len(query):
        raise ValueError("X must contain at least one query row")
    if not order or len(set(order)) != len(order) or any(j < 0 or j >= e.n_targets_ for j in order):
        raise ValueError("Invalid target group")
    for name, value in codes.items():
        if value.shape[:2] != (1, e.n_targets_):
            raise ValueError(f"{name} must cover all logical targets")
    idx = torch.as_tensor(order, dtype=torch.long, device=e.device_)
    selected = {k: v.to(e.device_).index_select(1, idx).detach().clone() for k, v in codes.items()}
    y = torch.from_numpy(e.Y_support_[None]).to(e.device_).index_select(2, idx)
    mask = torch.ones(1, len(order), dtype=torch.bool, device=e.device_)
    kinds = torch.as_tensor(e.target_types_[None], device=e.device_).index_select(1, idx)
    counts = torch.as_tensor(e.target_num_classes_[None], device=e.device_).index_select(1, idx)
    cats = torch.as_tensor(e.categorical_mask_[None], device=e.device_)
    cfg = InferenceConfig()
    for stage in (cfg.COL_CONFIG, cfg.ROW_CONFIG, cfg.ICL_CONFIG):
        stage.use_amp, stage.offload, stage.device = False, False, e.device_
    cfg.COL_CONFIG.max_batch_cells = cfg.ROW_CONFIG.max_batch_cells = max_batch_cells
    feature_group = getattr(model.col_embedder, "feature_group_size", 1)
    feature_group = feature_group if isinstance(feature_group, int) else 1
    tokens = math.ceil(e.X_support_.shape[1] / feature_group) + model.row_interactor.num_cls + len(order)
    step = min(query_chunk_size, max(1, max_batch_cells // tokens), max(1, 65535 // tokens))
    model.inference_query_chunk_size = step
    model.inference_support_chunk_size = min(support_chunk_size, max(1, 65535 // tokens))
    model.row_interactor.inference_max_batch_cells = max_batch_cells
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    blocks = {j: [] for j in order}
    quantiles = {j: [] for j in order if e.target_types_[j] == 2}
    model._multi_output_cache_busy = True
    try:
        model.clear_cache()
        with torch.inference_mode(), torch.autocast(device_type=e.device_.type, enabled=False):
            support = torch.from_numpy(e.X_support_[None]).to(e.device_)
            model.forward_with_cache(X_train=support, Y_train=y, target_mask=mask,
                target_types=kinds, target_num_classes=counts, cat_mask=cats,
                inference_config=cfg, use_cache=False, store_cache=True, **selected)
            del support
            for start in range(0, len(query), step):
                x = torch.from_numpy(np.asarray(query[None, start:start + step], dtype=np.float32)).to(e.device_)
                raw = model.forward_with_cache(X_test=x, cat_mask=cats, inference_config=cfg,
                    use_cache=True, store_cache=False, **selected)
                host = host_outputs(raw)
                for slot, j in enumerate(order):
                    if e.target_types_[j] == 1:
                        if host is not None:
                            value = host["classification_logits"][:, slot, :e.target_num_classes_[j]]
                        else:
                            value = raw["classification_logits"][0, :, slot].softmax(-1)
                            value = value[:, :e.target_num_classes_[j]].float().cpu().numpy()
                    else:
                        quant = np.sort(host["regression_quantiles"][:, slot] if host is not None else
                            raw["regression_quantiles"][0, :, slot].float().cpu().numpy(), axis=-1)
                        value = e.target_encoders_[j].inverse_transform(quant.mean(-1)[:, None])
                        quantiles[j].append(e.target_encoders_[j].inverse_transform(
                            quant.reshape(-1, 1)).reshape(quant.shape))
                    if not np.isfinite(value).all():
                        raise ValueError("Non-finite model prediction")
                    blocks[j].append(value)
                del raw, x
    finally:
        model.clear_cache()
        model._multi_output_cache_busy = False
    return (
        {target: np.concatenate(values) for target, values in blocks.items()},
        {target: np.concatenate(values) for target, values in quantiles.items() if values},
    )
