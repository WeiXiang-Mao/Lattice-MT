"""Bounded transfers for cached model outputs."""

import torch


def host_outputs(raw):
    """One transfer per output type, preserving CPU inverse transforms/reductions.

    Classification softmax still includes the complete checkpoint class axis
    before slicing each target's classes. Regression still uses NumPy sorting
    and averaging at the caller, retaining the old accumulation order/dtype.
    """
    classification = raw.get("classification_logits")
    if classification is not None and classification.is_cuda:
        free, _ = torch.cuda.mem_get_info(classification.device)
        if classification.numel() * 4 > min(64 * 1024**2, free // 16):
            return None  # Caller retains the original per-target streaming path.
    try:
        return _host_outputs(raw)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def _host_outputs(raw):
    out = {}
    for key in ("classification_logits", "regression_quantiles"):
        if key in raw:
            value = raw[key][0]
            if key == "classification_logits":
                value = value.softmax(-1)
            out[key] = value.float().cpu().numpy()
    return out
