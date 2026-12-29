"""Exact full-graph DPAS execution with layer-wise activation checkpointing.

The scientific path remains the frozen :mod:`adapters.dpas_graph` path: the
same official modules, graph, losses, optimizer, RNG seed, epoch order, and
V-only selector are used.  Only autograd activation retention changes.  Each
official encoder layer is recomputed during backward with PyTorch's
non-reentrant checkpoint engine, preserving RNG state for dropout.
"""

from __future__ import annotations

import types
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from . import dpas_graph as base


DPASGraphConfig = base.DPASGraphConfig
DEFAULT_CONFIG = base.DEFAULT_CONFIG
DPASGraphFit = base.DPASGraphFit
DPASGraphTaskResult = base.DPASGraphTaskResult
RUNTIME_OPTIMIZATION = (
    "exact_official_full_section_graph__nonreentrant_first_encoder_layer_"
    "activation_checkpoint__preserve_rng_state"
)
MEMORY_POLICY = {
    "graph_partitioning": False,
    "node_or_edge_dropping": False,
    "mixed_precision": False,
    "checkpoint_engine": "torch_nonreentrant",
    "checkpoint_granularity": "complete_first_official_encoder_layer",
    "preserve_rng_state": True,
}
_BASE_BUILD_OFFICIAL_MODEL = base.build_official_model


def _checkpointed_encoder_forward(
    self: Any,
    x: Any,
    edge_index: Any,
    edge_weight: Any = None,
    return_debug: bool = False,
) -> Any:
    if return_debug:
        raise ValueError("checkpointed formal execution does not request debug tensors")
    from dpas.models.dpas_graph import _edge_feat5

    edge_attr = self._ensure_edge_attr(edge_weight, x)
    spatial_base = edge_attr[:, 0]
    feature_base = edge_attr[:, 1]
    h = x
    for layer_index in range(len(self.conv_sp)):
        def layer(
            current: Any,
            w_sp0: Any,
            w_ft0: Any,
            layer_index: int = layer_index,
        ) -> Any:
            # This is operation-for-operation the checked-in upstream layer.
            feat_sp = _edge_feat5(current, edge_index, w_sp0)
            feat_ft = _edge_feat5(current, edge_index, w_ft0)
            r_sp = self.edge_calib_sp[layer_index](feat_sp).squeeze(1)
            r_ft = self.edge_calib_ft[layer_index](feat_ft).squeeze(1)
            w_sp = w_sp0 * r_sp
            w_ft = w_ft0 * r_ft
            if self.lambda_patch > 0:
                patch = self.edge_patch_ft[layer_index](feat_ft).squeeze(1)
                w_ft = w_ft + self.lambda_patch * patch
            w_sp = self._global_prune(w_sp, self.prune_ratio_sp)
            edge_attr_sp = torch.stack(
                [w_sp, torch.zeros_like(w_sp)], dim=1
            )
            edge_attr_ft = torch.stack(
                [torch.zeros_like(w_ft), w_ft], dim=1
            )
            u_sp = self.conv_sp[layer_index](
                current, edge_index, edge_attr_sp
            )
            u_ft = self.conv_ft[layer_index](
                current, edge_index, edge_attr_ft
            )
            if self.beta_cross != 0.0:
                u_sp = u_sp + self.beta_cross * self.cross_sp[layer_index](
                    u_ft - u_sp
                )
                u_ft = u_ft + self.beta_cross * self.cross_ft[layer_index](
                    u_sp - u_ft
                )
            output = self.skip[layer_index](current) + (u_sp + u_ft)
            output = self.norm[layer_index](output)
            output = self.act(output)
            return self.drop(output)

        if self.training and torch.is_grad_enabled() and layer_index == 0:
            h = checkpoint(
                layer,
                h,
                spatial_base,
                feature_base,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            h = layer(h, spatial_base, feature_base)
    return h


def build_official_model(*args: Any, **kwargs: Any) -> Any:
    model = _BASE_BUILD_OFFICIAL_MODEL(*args, **kwargs)
    model.encoder.forward = types.MethodType(
        _checkpointed_encoder_forward, model.encoder
    )
    model.adapter_provenance = dict(model.adapter_provenance)
    model.adapter_provenance.update(
        {
            "runtime_optimization": RUNTIME_OPTIMIZATION,
            "memory_policy": dict(MEMORY_POLICY),
        }
    )
    return model


def train_task(
    task: Any,
    config: DPASGraphConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
) -> DPASGraphFit:
    # Reuse the frozen implementation without duplicating its scientific
    # training loop.  A worker is single-threaded and processes one task at a
    # time, so the short-lived module-local substitution is deterministic.
    original = base.build_official_model
    base.build_official_model = build_official_model
    try:
        fit = base.train_task(task, config=config, device=device)
    finally:
        base.build_official_model = original
    fit.prepared.provenance["runtime_optimization"] = RUNTIME_OPTIMIZATION
    fit.prepared.provenance["memory_policy"] = dict(MEMORY_POLICY)
    return fit


def predict(*args: Any, **kwargs: Any) -> Any:
    return base.predict(*args, **kwargs)


def fit_predict_task(
    task: Any,
    config: DPASGraphConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
) -> DPASGraphTaskResult:
    fit = train_task(task, config=config, device=device)
    prediction = predict(
        fit.model,
        fit.prepared,
        fit.prepared.evaluation_indices,
        device=device,
    )
    result = DPASGraphTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_zscore=prediction,
    )
    result.metadata = {
        "runtime_adapter": "adapters.dpas_graph_checkpointed",
        "runtime_optimization": RUNTIME_OPTIMIZATION,
        "memory_policy": dict(MEMORY_POLICY),
    }
    return result


fit_predict = fit_predict_task


__all__ = [
    "DPASGraphConfig",
    "DEFAULT_CONFIG",
    "DPASGraphFit",
    "DPASGraphTaskResult",
    "RUNTIME_OPTIMIZATION",
    "MEMORY_POLICY",
    "build_official_model",
    "train_task",
    "predict",
    "fit_predict_task",
    "fit_predict",
]
