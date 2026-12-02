"""Batch compatible target groups and retain their support K/V during each query."""
import math
from dataclasses import dataclass

import numpy as np
import torch



@dataclass
class Job:
    engine: object
    query: object
    order: tuple
    codes: dict


def _compatible(j):
    e = j.engine
    return (id(e.model_), tuple(e.X_support_.shape), tuple(j.query.shape), len(j.order),
            tuple(sorted(j.codes)), str(e.device_))


def predict_jobs(jobs, *, fallback, batch_size=4, query_chunk_size=256,
                 support_chunk_size=256, max_batch_cells=262144):
    """Yield results in the original target-group order."""
    settings = (query_chunk_size, support_chunk_size, max_batch_cells)

    def run(group):
        try:
            return _run(group, *settings)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(group) == 1:
                job = group[0]
                return [fallback(
                    job.engine, job.query, job.order, job.codes,
                    query_chunk_size=query_chunk_size,
                    support_chunk_size=support_chunk_size,
                    max_batch_cells=max_batch_cells,
                )]
            middle = len(group) // 2
            return run(group[:middle]) + run(group[middle:])

    i = 0
    while i < len(jobs):
        engine = jobs[i].engine
        cells = engine.X_support_.shape[0] * engine.X_support_.shape[1]
        limit = min(batch_size, max(1, 2**20 // max(1, cells)))
        end = i + 1
        while end < min(len(jobs), i + limit) and _compatible(jobs[end]) == _compatible(jobs[i]):
            end += 1
        yield from run(jobs[i:end])
        i = end


def _run(jobs, query_chunk_size, support_chunk_size, max_batch_cells):
    from lattice_mt._model.inference_config import InferenceConfig
    e, model = jobs[0].engine, jobs[0].engine.model_
    if getattr(model, '_multi_output_cache_busy', False):
        raise RuntimeError('Concurrent inference on one estimator is unsupported')
    if model.training or next(model.parameters()).dtype != torch.float32 or next(model.parameters()).device != e.device_:
        raise ValueError('Batch inference requires an eval-mode FP32 model on the support device')
    B, T = len(jobs), len(jobs[0].order)
    for j in jobs:
        if not j.order or len(set(j.order)) != len(j.order) or any(t < 0 or t >= j.engine.n_targets_ for t in j.order):
            raise ValueError('Invalid target order')
        if any(v.shape[:2] != (1, j.engine.n_targets_) for v in j.codes.values()):
            raise ValueError('Codes must cover the full logical target domain')
    device = e.device_
    tensor = lambda a: torch.as_tensor(np.asarray(a), device=device)
    codes = {k: torch.cat([j.codes[k][:, list(j.order)].to(device) for j in jobs]) for k in jobs[0].codes}
    kinds = tensor(np.stack([j.engine.target_types_[list(j.order)] for j in jobs]))
    counts = tensor(np.stack([j.engine.target_num_classes_[list(j.order)] for j in jobs]))
    cats = tensor(np.stack([j.engine.categorical_mask_ for j in jobs]))
    mask = torch.ones((B, T), dtype=torch.bool, device=device)
    cfg = InferenceConfig()
    for stage in (cfg.COL_CONFIG, cfg.ROW_CONFIG, cfg.ICL_CONFIG):
        stage.use_amp, stage.offload, stage.device = False, False, device
    cfg.COL_CONFIG.max_batch_cells = cfg.ROW_CONFIG.max_batch_cells = max_batch_cells
    fg = getattr(model.col_embedder, 'feature_group_size', 1)
    fg = fg if isinstance(fg, int) else 1
    tokens = math.ceil(e.X_support_.shape[1] / fg) + model.row_interactor.num_cls + T
    step = min(query_chunk_size, max(1, max_batch_cells // (B * tokens)), max(1, 65535 // (B * tokens)))
    model.inference_query_chunk_size = step
    model.inference_support_chunk_size = min(support_chunk_size, max(1, 65535 // (B * tokens)))
    model.row_interactor.inference_max_batch_cells = max_batch_cells
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    values = [{t: [] for t in j.order} for j in jobs]
    quantiles = [{t: [] for t in j.order if j.engine.target_types_[t] == 2} for j in jobs]
    model._multi_output_cache_busy = True
    try:
        model.clear_cache()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            X = tensor(np.stack([j.engine.X_support_ for j in jobs])).float()
            Y = tensor(np.stack([j.engine.Y_support_[:, list(j.order)] for j in jobs])).float()
            model.forward_with_cache(
                X_train=X, Y_train=Y, target_mask=mask,
                target_types=kinds, target_num_classes=counts, cat_mask=cats,
                use_cache=False, store_cache=True, inference_config=cfg, **codes
            )
            del X, Y
            for start in range(0, len(jobs[0].query), step):
                X = tensor(np.stack([j.query[start:start + step] for j in jobs])).float()
                raw = model.forward_with_cache(X_test=X, cat_mask=cats, inference_config=cfg,
                    use_cache=True, store_cache=False, **codes)
                for lane, job in enumerate(jobs):
                    engine = job.engine
                    for slot, target in enumerate(job.order):
                        if engine.target_types_[target] == 1:
                            v = raw['classification_logits'][lane, :, slot].softmax(-1)
                            v = v[:, :engine.target_num_classes_[target]].float().cpu().numpy()
                        else:
                            q = np.sort(raw['regression_quantiles'][lane, :, slot].float().cpu().numpy(), axis=-1)
                            v = engine.target_encoders_[target].inverse_transform(q.mean(-1)[:, None])
                            quantiles[lane][target].append(engine.target_encoders_[target].inverse_transform(q.reshape(-1, 1)).reshape(q.shape))
                        if not np.isfinite(v).all():
                            raise ValueError('Non-finite prediction')
                        values[lane][target].append(v)
                del raw, X
    finally:
        model.clear_cache()
        model._multi_output_cache_busy = False
    return [
        (
            {target: np.concatenate(blocks) for target, blocks in group_values.items()},
            {target: np.concatenate(blocks) for target, blocks in group_quantiles.items() if blocks},
        )
        for group_values, group_quantiles in zip(values, quantiles, strict=True)
    ]
