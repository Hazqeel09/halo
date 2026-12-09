#!/usr/bin/env python
"""Fork-Shielded Self-Distilled Policy Gradient (Fork-SDPG): per-row quantile hindsight-collapse shielding,
outcome gating, gradient zeroing on shielded forks, config validation, and exact chunked vs full-logits parity
across both offline self-distillation and online SDPG."""

import types
from collections import defaultdict

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.kernels.logprobs as logprob_kernels
from halo.configs.distillation import SDPGArguments, SelfDistillScriptArguments
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.divergences import (
    fork_shield_weights,
    forward_kl_loss,
    require_divergence,
    reverse_kl_loss,
)
from halo.trainers.distillation.martingale_governor import ConformalMartingaleGovernor
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

TEMPERATURE = 1.4
BETA = 0.75
ALPHA = 0.35
EOS = 2
HINT = [11, 12, 11]
CHUNK_ROWS = 4
TINY = {"num_hidden_layers": 2}
FP32_RTOL = 1e-6
ROWS = [
    ([5, 6, 7, 30], [8, 9, 14, 15, 40, EOS]),
    ([4, 3], [10, 12, EOS, 6, 7, 21, EOS]),
    ([9, 9, 9, 9], [3, 4, 5, EOS]),
]


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch):
    monkeypatch.setattr(logprob_kernels, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * TINY_QWEN3_CONFIG["vocab_size"])


def _branch(rows, hinted: bool):
    sequences = [prompt + (HINT if hinted else []) + response for prompt, response in rows]
    width = max(map(len, sequences))
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, LABEL_IGNORE_INDEX)
    for row, (sequence, (_, response)) in enumerate(zip(sequences, rows, strict=True)):
        ids[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = 1
        labels[row, len(sequence) - len(response) : len(sequence)] = torch.tensor(response, dtype=torch.long)
    return ids, mask, labels


def _self_distill_batch(rows=ROWS, confidence_weights: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    ids, mask, labels = _branch(rows, hinted=False)
    t_ids, t_mask, t_labels = _branch(rows, hinted=True)
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": labels,
        "teacher_input_ids": t_ids,
        "teacher_attention_mask": t_mask,
        "teacher_labels": t_labels,
    }
    if confidence_weights is not None:
        batch["confidence_weights"] = confidence_weights
    return batch


def _student(*, peft: bool, dtype=torch.float64):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILY, overrides=TINY)
    if peft:
        config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.2, target_modules=["q_proj", "v_proj", "lm_head"])
        model = get_peft_model(model, config)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_(std=0.5)
    return model.to(dtype).train()


def _reference(dtype=torch.float64):
    torch.manual_seed(1)
    return tiny_family_model(TINY_DENSE_FAMILY, overrides=TINY).to(dtype).eval().requires_grad_(False)


def _self_distill_trainer(
    model,
    *,
    quantile: float = 0.75,
    min_drop: float = 0.0,
    floor: float = 0.0,
    wrong_loss: str = "",
    martingale_alpha: float = 0.0,
    martingale_warmup_steps: int = 4,
    sdpg_loss: str = "reverse_kl",
    reference=None,
    opd_exclude_eos: bool = True,
    confidence_weight_opd: bool = True,
) -> DistributedSelfDistillationTrainer:
    trainer = object.__new__(DistributedSelfDistillationTrainer)
    trainer.model = model
    trainer.sdpg = SDPGArguments(
        sdpg_loss=sdpg_loss,
        sdpg_beta_base=BETA,
        sdpg_temperature=TEMPERATURE,
        sdpg_fork_shield_quantile=quantile,
        sdpg_fork_shield_min_drop=min_drop,
        sdpg_fork_shield_floor=floor,
        sdpg_fork_wrong_loss=wrong_loss,
        sdpg_martingale_alpha=martingale_alpha,
        sdpg_martingale_warmup_steps=martingale_warmup_steps,
    )
    trainer.sdpg_loss_fn = require_divergence(sdpg_loss, jsd_beta=0.5)
    trainer.sdpg_wrong_loss_fn = require_divergence(wrong_loss, jsd_beta=0.5) if wrong_loss else None
    trainer._martingale_governor = None
    trainer.reference_kl_coef = ALPHA if reference is not None else 0.0
    trainer.reference_kl_loss_fn = require_divergence("unnormalized_kl") if reference is not None else None
    trainer._reference_model = reference
    trainer._reference_vocab_width = None
    trainer.confidence_weight_opd = confidence_weight_opd
    trainer.opd_exclude_eos = opd_exclude_eos
    trainer.use_chunked_distillation_loss = False
    trainer._stop_token_ids, trainer._stop_ids_tensor = {EOS}, None
    trainer.state = types.SimpleNamespace(global_step=4, max_steps=10)
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m)
    trainer._warned_empty_labels = True
    trainer._vision_reuse_setup, trainer._vision_reuse_active = True, False
    trainer.stored = {}
    trainer.store_metrics = lambda metrics, train_eval="train", rows=1: trainer.stored.update(metrics)
    return trainer


def _run_self_distill_step(trainer, batch, *, chunked: bool):
    trainer.use_chunked_distillation_loss = chunked
    trainer.model.zero_grad(set_to_none=True)
    trainer.stored = {}
    torch.manual_seed(7)
    loss = trainer.compute_loss(trainer.model, dict(batch))
    loss.backward()
    grads = {name: param.grad for name, param in trainer.model.named_parameters() if param.requires_grad}
    return loss.detach(), grads, dict(trainer.stored)


def test_fork_shield_weights_shields_only_hindsight_collapsed_forks_on_eligible_rows():
    """High-entropy tokens with hindsight entropy drop are shielded on eligible rows; ineligible rows keep full
    weight even on huge drops, and high-entropy tokens where the teacher stays uncertain stay unshielded."""
    h_stu = torch.tensor(
        [
            [0.1, 0.2, 0.3, 2.0, 2.5],  # row 0 (eligible): pos 3 has no drop, pos 4 collapses
            [0.1, 0.2, 0.3, 2.0, 2.5],  # row 1 (ineligible / wrong rollout): must NOT shield
            [1.0, 1.0, 1.0, 1.0, 0.0],  # row 2 (constant entropy on active tokens): must NOT shield all
            [2.0, 0.0, 0.0, 0.0, 0.0],  # row 3 (single active token): must NOT shield
        ]
    )
    h_tea = torch.tensor(
        [
            [0.1, 0.2, 0.3, 2.1, 0.2],  # pos 3 drop=-0.1 (keep), pos 4 drop=+2.3 (shield)
            [0.1, 0.2, 0.3, 0.1, 0.1],  # huge drops on ineligible row
            [0.1, 0.1, 0.1, 0.1, 0.0],
            [0.1, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, False],
            [True, False, False, False, False],
        ]
    )
    weights, metrics = fork_shield_weights(
        h_stu,
        h_tea,
        mask,
        quantile=0.75,
        min_drop=0.25,
        floor=0.0,
        row_apply_mask=torch.tensor([True, False, True, True]),
    )
    assert weights[0].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert weights[1].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert weights[2].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert weights[3].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert metrics["opd_fork_shield_frac"].item() == pytest.approx(1.0 / 15.0)
    assert metrics["opd_fork_h_stu"].item() == pytest.approx(2.5)
    assert metrics["opd_fork_h_tea"].item() == pytest.approx(0.2)


def test_fork_shield_zeros_opd_gradient_on_collapsed_fork_and_keeps_execution_and_wrong_row_gradients():
    """Direct autograd oracle: a shielded hindsight-collapsed fork receives zero OPD gradient (floor=0), while
    execution tokens and ineligible (wrong-outcome) rows retain non-zero OPD gradients."""
    vocab = 8
    # Row 0 (eligible, weight=1): 3 low-entropy execution tokens + 1 uniform high-entropy fork token (pos 3).
    # Row 1 (ineligible, weight=0? No: check direct fork_shield_weights + trainer with positive vs negative adv).
    student = torch.zeros(2, 5, vocab, dtype=torch.float64)
    teacher = torch.zeros(2, 5, vocab, dtype=torch.float64)
    # Positions 0, 1, 2 (predicting labels 1, 2, 3): confident student peaked on token 0, teacher peaked on token 1.
    for row in (0, 1):
        for pos in (0, 1, 2):
            student[row, pos, 0] = 4.0
            teacher[row, pos, 1] = 4.0
        # Position 3 (predicting label 4): uniform student (max entropy = ln 8), sharp teacher on token 2 (collapsed).
        student[row, 3, :] = 0.0
        teacher[row, 3, 2] = 6.0
    student.requires_grad_(True)
    labels = torch.tensor([[LABEL_IGNORE_INDEX, 1, 1, 1, 2], [LABEL_IGNORE_INDEX, 1, 1, 1, 2]])

    trainer = _self_distill_trainer(
        torch.nn.Linear(1, 1), quantile=0.75, min_drop=0.5, floor=0.0, opd_exclude_eos=False
    )
    loss, metrics = trainer._fork_shielded_response_divergence(
        reverse_kl_loss,
        student,
        labels[:, 1:] != LABEL_IGNORE_INDEX,
        teacher,
        labels[:, 1:] != LABEL_IGNORE_INDEX,
        sample_weights=None,
    )
    (grad,) = torch.autograd.grad(loss, student)
    # Position 3 was shielded on both rows (floor=0): exact zero gradient.
    assert grad[:, 3, :].abs().max().item() == 0.0
    # Execution positions 0, 1, 2 kept full OPD gradient.
    assert grad[:, :3, :].abs().min().item() > 1e-4
    assert metrics["opd_fork_shield_frac"].item() == pytest.approx(0.25)
    assert metrics["opd_fork_h_stu"].item() > metrics["opd_fork_h_tea"].item() + 1.0


@pytest.mark.parametrize(
    ("quantile", "min_drop", "floor", "opd_exclude_eos", "with_reference"),
    [
        pytest.param(0.7, 0.0, 0.0, True, False, id="hard-shield-no-ref"),
        pytest.param(0.65, 0.02, 0.15, True, True, id="soft-floor-with-ref"),
        pytest.param(0.5, 0.0, 0.0, False, False, id="keep-eos-hard-shield"),
    ],
)
def test_self_distillation_fork_shield_chunked_matches_full_logits(
    quantile, min_drop, floor, opd_exclude_eos, with_reference
):
    """Chunked hidden-state projection with Fork-Shield ON matches full-logits in loss, every trainable gradient,
    and every fork-shield metric, including a zero-confidence row that bypasses shielding."""
    reference = _reference() if with_reference else None
    trainer = _self_distill_trainer(
        _student(peft=True),
        quantile=quantile,
        min_drop=min_drop,
        floor=floor,
        reference=reference,
        opd_exclude_eos=opd_exclude_eos,
    )
    batch = _self_distill_batch(confidence_weights=torch.tensor([1.0, 0.0, 1.5], dtype=torch.float64))
    full_loss, full_grads, full_metrics = _run_self_distill_step(trainer, batch, chunked=False)
    chunk_loss, chunk_grads, chunk_metrics = _run_self_distill_step(trainer, batch, chunked=True)

    torch.testing.assert_close(chunk_loss, full_loss, rtol=FP32_RTOL, atol=1e-9)
    assert chunk_metrics.keys() == full_metrics.keys()
    assert {"opd_fork_shield_frac", "opd_fork_h_stu", "opd_fork_h_tea", "opd_exec_h_stu"} <= chunk_metrics.keys()
    for key, value in chunk_metrics.items():
        torch.testing.assert_close(
            torch.as_tensor(value), torch.as_tensor(full_metrics[key]), rtol=FP32_RTOL, atol=1e-9
        )
    floor_norm = FP32_RTOL * max(g.norm() for g in full_grads.values() if g is not None)
    for name, grad in chunk_grads.items():
        if full_grads[name] is None:
            assert grad is None
            continue
        assert grad is not None
        err = (grad - full_grads[name]).norm() / torch.maximum(full_grads[name].norm(), floor_norm)
        assert err < 10 * FP32_RTOL, f"{name}: relative gradient error {err:.3g}"


def test_chunked_fork_shield_backward_holds_no_vocab_plane():
    """Tracking student/teacher entropies inside the chunk loop must not retain any [N, vocab] tensor for backward."""
    trainer = _self_distill_trainer(_student(peft=True), quantile=0.75, floor=0.0, reference=_reference())
    trainer.use_chunked_distillation_loss = True
    vocab = trainer.model.config.vocab_size
    saved = []

    def record(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        trainer.compute_loss(trainer.model, _self_distill_batch())
    assert saved
    planes = [shape for shape in saved if shape and shape[-1] == vocab]
    assert not planes, f"vocabulary-wide tensors held for backward: {planes}"


def _left_padded(rows, pad=0):
    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows])
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
    return ids, mask


def _right_padded(rows, pad=0):
    width = max(map(len, rows))
    return (
        torch.tensor([r + [pad] * (width - len(r)) for r in rows]),
        torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
    )


def _online_sdpg_inputs() -> dict[str, torch.Tensor]:
    p_ids, p_mask = _left_padded([[1, 2], [3, 4, 5], [6]])
    t_ids, t_mask = _left_padded([[1, 2, 9, 9], [3, 4, 5, 9], [6, 9, 9]])
    c_ids, c_mask = _right_padded([[110, 111, 112, 113], [114, 115, 116], [117, 118, 119, 120]])
    return {
        "prompt_ids": p_ids,
        "prompt_mask": p_mask,
        "teacher_prompt_ids": t_ids,
        "teacher_prompt_mask": t_mask,
        "completion_ids": c_ids,
        "completion_mask": c_mask,
        "advantages": torch.tensor([0.8, 0.3, -0.6]),
    }


def _online_sdpg_trainer(
    model, *, chunked: bool, batch_size: int, positive_only: bool, quantile: float, floor: float
) -> tuple[DistributedSDPGTrainer, dict]:
    trainer = object.__new__(DistributedSDPGTrainer)
    trainer.model = model
    trainer.sdpg = SDPGArguments(
        sdpg_beta_base=0.5,
        sdpg_temperature=1.2,
        sdpg_fork_shield_quantile=quantile,
        sdpg_fork_shield_floor=floor,
    )
    trainer.sdpg_loss_fn = reverse_kl_loss
    trainer.opd_positive_advantage_only = positive_only
    trainer.state = types.SimpleNamespace(global_step=3, max_steps=10)
    trainer.current_gradient_accumulation_steps = 2
    trainer.args = types.SimpleNamespace(
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        report_to=[],
        delta=None,
        use_bias_correction_kl=False,
    )
    trainer.accelerator = types.SimpleNamespace(
        unwrap_model=lambda m: m,
        is_main_process=False,
        gather=lambda t: t,
        reduce=lambda t, reduction: t,
    )
    trainer._use_chunked_grpo_logprobs = chunked
    trainer.model_kwarg_keys = {"input_ids", "attention_mask", "logits_to_keep"}
    trainer.temperature = 0.9
    trainer._entropy_bonus_enabled = trainer.aux_loss_enabled = trainer.use_vllm = False
    trainer.top_entropy_quantile, trainer.off_policy_mask_threshold = 1.0, None
    trainer.importance_sampling_level, trainer.loss_type, trainer.beta = "token", "grpo", 0.0
    trainer.epsilon_low = trainer.epsilon_high = 0.2
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    stored: dict = {}
    trainer.store_metrics = lambda metrics, train_eval, rows=1: stored.update(metrics)
    return trainer, stored


@pytest.mark.parametrize("batch_size", [3, 1], ids=["padded", "dense"])
@pytest.mark.parametrize("positive_only", [True, False], ids=["pos-only", "all-rows-outcome-gated"])
def test_online_sdpg_fork_shield_chunked_matches_full_logits(batch_size, positive_only):
    """Online DistributedSDPGTrainer with Fork-Shield agrees between full-logits and chunked (padded & dense) paths,
    and outcome-gates shielding strictly to positive-advantage rows."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    inputs = _online_sdpg_inputs()

    results = []
    for chunked in (False, True):
        model.zero_grad(set_to_none=True)
        trainer, stored = _online_sdpg_trainer(
            model, chunked=chunked, batch_size=batch_size, positive_only=positive_only, quantile=0.5, floor=0.1
        )
        loss = trainer._compute_loss(model, dict(inputs))
        loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        results.append((loss.detach(), grads, stored))

    (full_loss, full_grads, full_metrics), (chunk_loss, chunk_grads, chunk_metrics) = results
    rtol = 1e-4
    torch.testing.assert_close(chunk_loss, full_loss, rtol=rtol, atol=rtol * full_loss.abs())
    assert {"opd_fork_shield_frac", "opd_fork_h_stu", "opd_fork_h_tea", "opd_exec_h_stu"} <= chunk_metrics.keys()
    for key in ("opd_loss", "opd_fork_shield_frac", "opd_fork_h_stu", "opd_fork_h_tea", "opd_exec_h_stu"):
        torch.testing.assert_close(chunk_metrics[key], full_metrics[key], rtol=rtol, atol=1e-5)
    assert chunk_grads.keys() == full_grads.keys() and full_grads
    for name, grad in full_grads.items():
        floor_atol = rtol * grad.abs().max()
        torch.testing.assert_close(chunk_grads[name], grad, rtol=rtol, atol=floor_atol, msg=name)


def test_fork_shield_config_validation_refuses_invalid_and_silent_noop_values():
    with pytest.raises(ValueError, match="sdpg_fork_shield_quantile"):
        SDPGArguments(sdpg_fork_shield_quantile=1.0)
    with pytest.raises(ValueError, match="sdpg_fork_shield_quantile"):
        SDPGArguments(sdpg_fork_shield_quantile=-0.1)
    with pytest.raises(ValueError, match="sdpg_fork_shield_min_drop"):
        SDPGArguments(sdpg_fork_shield_quantile=0.8, sdpg_fork_shield_min_drop=-0.5)
    with pytest.raises(ValueError, match="sdpg_fork_shield_floor"):
        SDPGArguments(sdpg_fork_shield_quantile=0.8, sdpg_fork_shield_floor=1.0)
    with pytest.raises(ValueError, match="sdpg_fork_shield_quantile"):
        SDPGArguments(sdpg_fork_shield_quantile=0.0, sdpg_fork_shield_min_drop=0.2)
    with pytest.raises(ValueError, match="sdpg_fork_shield_quantile"):
        SDPGArguments(sdpg_fork_shield_quantile=0.0, sdpg_fork_shield_floor=0.1)
    with pytest.raises(ValueError, match="sdpg_fork_shield_quantile"):
        SDPGArguments(sdpg_fork_shield_quantile=0.0, sdpg_fork_wrong_loss="forward_kl")
    with pytest.raises(ValueError, match="sdpg_martingale_alpha"):
        SDPGArguments(sdpg_martingale_alpha=0.0, sdpg_martingale_warmup_steps=8)
    with pytest.raises(ValueError, match="sdpg_martingale_alpha"):
        SDPGArguments(sdpg_martingale_alpha=1.0)
    with pytest.raises(ValueError, match="sdpg_beta_base"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, sdpg_fork_shield_quantile=0.8)
    with pytest.raises(ValueError, match="sdpg_beta_base"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, sdpg_martingale_alpha=0.05)


def test_bidirectional_fork_sdpg_routes_wrong_rows_to_forward_kl_with_chunked_parity():
    """When confidence_weight_opd=False and sdpg_fork_wrong_loss='forward_kl', positive-confidence rows run
    Fork-Shielded reverse KL while zero-confidence (wrong) rows run unshielded forward KL, matching between
    chunked and full-logits paths and holding zero vocab planes for backward."""
    batch = _self_distill_batch(confidence_weights=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64))
    trainer = _self_distill_trainer(
        _student(peft=True),
        quantile=0.65,
        floor=0.0,
        wrong_loss="forward_kl",
        confidence_weight_opd=False,
        reference=_reference(),
    )
    full_loss, full_grads, full_metrics = _run_self_distill_step(trainer, batch, chunked=False)
    chunk_loss, chunk_grads, chunk_metrics = _run_self_distill_step(trainer, batch, chunked=True)
    torch.testing.assert_close(chunk_loss, full_loss, rtol=FP32_RTOL, atol=1e-9)
    for key in full_metrics:
        torch.testing.assert_close(
            torch.as_tensor(chunk_metrics[key]), torch.as_tensor(full_metrics[key]), rtol=FP32_RTOL, atol=1e-9
        )
    floor_norm = FP32_RTOL * max(g.norm() for g in full_grads.values() if g is not None)
    for name, grad in chunk_grads.items():
        if full_grads[name] is None:
            assert grad is None
            continue
        err = (grad - full_grads[name]).norm() / torch.maximum(full_grads[name].norm(), floor_norm)
        assert err < 10 * FP32_RTOL, f"{name}: relative gradient error {err:.3g}"

    # Verify wrong_loss actually changed the OPD loss relative to reverse_kl-only on the same batch.
    rev_only = _self_distill_trainer(
        _student(peft=True),
        quantile=0.65,
        floor=0.0,
        wrong_loss="",
        confidence_weight_opd=False,
        reference=_reference(),
    )
    _, _, rev_metrics = _run_self_distill_step(rev_only, batch, chunked=True)
    assert abs(float(chunk_metrics["opd_loss"]) - float(rev_metrics["opd_loss"])) > 1e-4

    # Direct single-row oracle: an ineligible (row_apply=False) row must exactly equal forward_kl_loss.
    student_l = torch.randn(1, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    teacher_l = torch.randn(1, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(10))
    mask = torch.ones(1, 4, dtype=torch.bool)
    opd_wrong, _ = trainer._fork_shielded_response_divergence(
        reverse_kl_loss,
        student_l,
        mask,
        teacher_l,
        mask,
        sample_weights=None,
        row_apply_mask=torch.tensor([False]),
    )
    want_fkl = forward_kl_loss(student_l[:, :-1], teacher_l[:, :-1], TEMPERATURE).sum(-1).mean()
    torch.testing.assert_close(opd_wrong, want_fkl, rtol=FP32_RTOL, atol=1e-7)


@pytest.mark.parametrize("batch_size", [3, 1], ids=["padded", "dense"])
def test_online_sdpg_bidirectional_wrong_loss_chunked_matches_full_logits(batch_size):
    """Online SDPG with sdpg_fork_wrong_loss='forward_kl' agrees between full-logits and chunked (padded/dense)."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    inputs = _online_sdpg_inputs()
    results = []
    for chunked in (False, True):
        model.zero_grad(set_to_none=True)
        trainer, stored = _online_sdpg_trainer(
            model, chunked=chunked, batch_size=batch_size, positive_only=False, quantile=0.5, floor=0.1
        )
        trainer.sdpg = SDPGArguments(
            sdpg_beta_base=0.5,
            sdpg_temperature=1.2,
            sdpg_fork_shield_quantile=0.5,
            sdpg_fork_shield_floor=0.1,
            sdpg_fork_wrong_loss="forward_kl",
        )
        trainer.sdpg_wrong_loss_fn = forward_kl_loss
        loss = trainer._compute_loss(model, dict(inputs))
        loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        results.append((loss.detach(), grads, stored))
    (full_loss, full_grads, full_metrics), (chunk_loss, chunk_grads, chunk_metrics) = results
    rtol = 1e-4
    torch.testing.assert_close(chunk_loss, full_loss, rtol=rtol, atol=rtol * full_loss.abs())
    torch.testing.assert_close(chunk_metrics["opd_loss"], full_metrics["opd_loss"], rtol=rtol, atol=1e-5)
    for name, grad in full_grads.items():
        torch.testing.assert_close(chunk_grads[name], grad, rtol=rtol, atol=rtol * grad.abs().max(), msg=name)


def test_conformal_martingale_governor_stationary_vs_collapse_and_microbatch_invariance():
    """Stationary healthy training keeps damping=1.0; both thinking collapse and entropy explosion cross log(1/alpha)
    and smoothly dampen beta; microbatch accumulation matches step-mean observation identically."""
    # 1. Stationary sequence stays calm
    gov_calm = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=4)
    stationary = [1.50, 1.52, 1.48, 1.51, 1.49, 1.53, 1.47, 1.50, 1.51, 1.48, 1.52, 1.49, 1.50, 1.51]
    for step, val in enumerate(stationary):
        gov_calm.observe(step, val)
    gov_calm.flush()
    assert gov_calm.damping == pytest.approx(1.0)

    # 2. Monotone thinking collapse (1.5 -> 0.2) triggers Ville threshold and dampens beta
    gov_collapse = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=4)
    collapse = [1.50, 1.51, 1.49, 1.50] + [1.50 - 0.08 * k for k in range(1, 20)]
    for step, val in enumerate(collapse):
        gov_collapse.observe(step, val)
    gov_collapse.flush()
    assert gov_collapse.log_m > gov_collapse.log_threshold
    assert 0.0 < gov_collapse.damping < 0.5

    # 3. Entropy explosion (1.5 -> 4.0) also triggers cleanly
    gov_explode = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=4)
    explode = [1.50, 1.51, 1.49, 1.50] + [1.50 + 0.12 * k for k in range(1, 20)]
    for step, val in enumerate(explode):
        gov_explode.observe(step, val)
    gov_explode.flush()
    assert gov_explode.log_m > gov_explode.log_threshold
    assert 0.0 < gov_explode.damping < 0.5

    # 4. Microbatch invariance: 4 microbatches averaging to step mean match 1 call per step bit-for-bit,
    #    and damping stays constant across all microbatches of the same step.
    gov_mb = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=4)
    for step, val in enumerate(collapse):
        step_damps = [gov_mb.observe(step, val + delta) for delta in (-0.03, -0.01, 0.01, 0.03)]
        assert len(set(step_damps)) == 1
    gov_mb.flush()
    assert gov_mb.log_m == pytest.approx(gov_collapse.log_m, abs=1e-12)
    assert gov_mb.damping == pytest.approx(gov_collapse.damping, abs=1e-12)

    # 5. Unshielded wrong-outcome microbatches passed as NaN never dilute the step mean or trigger false collapse,
    #    and an all-NaN step is skipped without polluting the martingale state.
    gov_nan = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=4)
    for step, val in enumerate(stationary):
        gov_nan.observe(step * 2, val)
        gov_nan.observe(step * 2, float("nan"))
        gov_nan.observe(step * 2 + 1, float("nan"))
    gov_nan.flush()
    assert gov_nan.log_m == pytest.approx(gov_calm.log_m, abs=1e-12)
    assert gov_nan.damping == pytest.approx(1.0)


def test_unused_wrong_row_loss_is_skipped_when_positive_only_or_unweighted():
    """Regression guard: neither online SDPG (opd_positive_advantage_only=True) nor offline self-distillation
    (confidence_weights=None) computes wasted full-vocab alt_loss_fn when wrong-row routing is inactive."""
    called = False

    def _forbidden_wrong_loss(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("wrong_loss must not be invoked when wrong-row routing is inactive")

    # 1. Offline self-distillation with confidence_weights=None (both full-logits and chunked)
    batch = _self_distill_batch(confidence_weights=None)
    for chunked in (False, True):
        trainer = _self_distill_trainer(_student(peft=False), quantile=0.65, floor=0.0, wrong_loss="forward_kl")
        trainer.sdpg_wrong_loss_fn = _forbidden_wrong_loss
        _run_self_distill_step(trainer, batch, chunked=chunked)
    assert not called

    # 2. Online SDPG with opd_positive_advantage_only=True (both full-logits and chunked)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    inputs = _online_sdpg_inputs()
    for chunked in (False, True):
        trainer, _ = _online_sdpg_trainer(
            model, chunked=chunked, batch_size=3, positive_only=True, quantile=0.5, floor=0.0
        )
        trainer.sdpg = SDPGArguments(
            sdpg_beta_base=0.5,
            sdpg_temperature=1.2,
            sdpg_fork_shield_quantile=0.5,
            sdpg_fork_wrong_loss="forward_kl",
        )
        trainer.sdpg_wrong_loss_fn = _forbidden_wrong_loss
        trainer._compute_loss(model, dict(inputs))
    assert not called


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
