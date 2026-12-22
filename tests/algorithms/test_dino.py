import copy
import math
import warnings

import pytest
import torch
import torch.nn as nn

from optastra import Algorithm, Backbone, ComponentRef, Optimizer, Trainer
from optastra.algorithms import DINOConfig, DINOHead, DINOHeadConfig, DINOModel, DINOTask, EMACentering, SinkhornKnopp
from optastra.losses import koleo_loss, soft_cross_entropy
from optastra.optim import ParamGroupConfig, cosine_schedule, linear_warmup
from optastra.training import Checkpointer
from optastra.training.hooks import Hook

HEAD = {"hidden_dim": 16, "bottleneck_dim": 8, "num_prototypes": 12}
VIT = ("vit_tiny", {"img_size": 32, "patch_size": 8, "depth": 2, "embed_dim": 24, "num_heads": 2})
CONVNEXT = ("convnext_tiny", {"depths": (1, 1, 1, 1), "dims": (8, 16, 24, 32)})
TOKENS = 16   # patches of a 32 px view


def _build(name="dino", backbone=VIT, **overrides) -> tuple[DINOTask, DINOModel]:
    overrides = {"head": HEAD, "freeze_prototypes_steps": 0, **overrides}
    algo = Algorithm.create(name, backbone=backbone, **overrides)
    return algo, algo.build_model()


def _views(num_local=2, batch=4, seed=0, sizes=(32, 16)) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, 3, s, s, generator=g) for s in [sizes[0]] * 2 + [sizes[1]] * num_local]


def _train(trainer, loader, max_iter):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer.train(loader, max_iter=max_iter)


def _trainer(algo, model, **kwargs) -> Trainer:
    return Trainer(model, algo, Optimizer.create("adamw", model, lr=1e-3), hooks=algo.hooks(), device="cpu", **kwargs)


def _snapshot(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


# --- construction ------------------------------------------------------------------

@pytest.mark.parametrize("backbone", ["resnet18", VIT, CONVNEXT], ids=["resnet", "vit", "convnext"])
def test_trains_any_backbone_on_mixed_view_sizes(backbone):
    torch.manual_seed(0)
    algo, model = _build(backbone=backbone, koleo_weight=0.1)
    before = _snapshot(model)
    trainer = _trainer(algo, model)
    # stride-32 CNNs need views of at least 32 px
    _train(trainer, [{"views": _views(seed=i, sizes=(64, 32))} for i in range(2)], 2)
    assert math.isfinite(trainer.storage.latest()["total_loss"])
    after = _snapshot(model)
    for part in ("student_backbone.", "student_head.", "teacher_backbone.", "teacher_head.", "cls_targets."):
        assert any(k.startswith(part) and not torch.equal(before[k], after[k]) for k in after), part


def test_teacher_starts_as_a_frozen_copy():
    _, model = _build("ibot", patch_head=HEAD)
    pairs = model._pairs()
    assert len(pairs) == 3   # backbone, head, patch head (a ViT needs no neck)
    for student, teacher in pairs:
        assert all(torch.equal(a, b) for a, b in zip(student.parameters(), teacher.parameters()))
        assert all(p.requires_grad for p in student.parameters())
        assert not any(p.requires_grad for p in teacher.parameters())


def test_teacher_has_no_stochastic_layers_but_trains_its_batchnorm():
    vit = (VIT[0], {**VIT[1], "drop_path_rate": 0.5, "attn_dropout": 0.5, "dropout": 0.5})
    _, model = _build(backbone=vit)
    model.eval()
    model.train()
    x = torch.randn(4, 3, 32, 32)
    assert torch.equal(model.teacher_backbone(x).pooled, model.teacher_backbone(x).pooled)
    assert not torch.equal(model.student_backbone(x).pooled, model.student_backbone(x).pooled)

    _, model = _build(backbone="resnet18")
    norms = [m for m in model.teacher_backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms and all(m.training for m in norms)
    model.eval()
    assert not any(m.training for m in norms)


def test_config_accepts_plain_dicts_and_rejects_bad_values():
    cfg = DINOConfig(backbone="resnet18", head=HEAD, masker=("random_patch_mask", {"probability": 1.0}))
    assert cfg.head == DINOHeadConfig(**HEAD)
    assert cfg.masker == ComponentRef("random_patch_mask", {"probability": 1.0})
    with pytest.raises(ValueError, match="teacher_targets"):
        DINOConfig(teacher_targets="nope")
    with pytest.raises(ValueError, match="without BatchNorm"):
        DINOConfig(patch_loss_weight=1.0, head={**HEAD, "norm": "batchnorm1d"})


def test_patch_loss_on_a_cnn_is_a_clear_error():
    with pytest.raises(ValueError, match="cannot mask patches"):
        _build("ibot", backbone="resnet18")


def test_global_views_must_come_first():
    algo, model = _build()
    views = _views()
    with pytest.raises(ValueError, match="global views first"):
        algo.run_step(model, {"views": [views[0], views[2], views[1]]})
    with pytest.raises(ValueError, match=">= 2 views"):
        algo.run_step(model, {"views": views[:1]})


# --- head and targets ----------------------------------------------------------------

def test_head_returns_cosines_to_the_prototypes():
    head = DINOHead(6, DINOHeadConfig(**HEAD))
    x = torch.randn(5, 6)
    z = head.mlp(x)
    expected = torch.stack([torch.cosine_similarity(z, p[None], dim=-1) for p in head.prototypes], dim=1)
    torch.testing.assert_close(head(x), expected)


def test_frozen_prototypes_get_zero_gradient_and_do_not_turn():
    algo, model = _build(freeze_prototypes_steps=1)
    trainer = _trainer(algo, model)
    direction = lambda: nn.functional.normalize(model.student_head.prototypes.detach(), dim=-1)
    start, mlp = direction(), model.student_head.mlp.mlp[0].weight.detach().clone()
    _train(trainer, [{"views": _views()}], 1)
    assert torch.count_nonzero(model.student_head.prototypes.grad) == 0   # present, not None
    torch.testing.assert_close(direction(), start)
    assert not torch.equal(model.student_head.mlp.mlp[0].weight, mlp)
    trainer.state.start_iter = 1
    _train(trainer, [{"views": _views(seed=1)}], 2)
    assert not torch.allclose(direction(), start)


def test_centering_uses_the_old_center_then_updates_it():
    centering = EMACentering(3, momentum=0.9)
    centering.center.copy_(torch.tensor([1.0, 0.0, 0.0]))
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    expected = torch.softmax((logits - torch.tensor([1.0, 0.0, 0.0])) / 0.5, dim=-1)
    torch.testing.assert_close(centering(logits, 0.5), expected)
    torch.testing.assert_close(centering.center, torch.tensor([0.9 + 0.2, 0.2, 0.2]))

    centering.eval()
    center = centering.center.clone()
    centering(logits, 0.5)
    assert torch.equal(centering.center, center)
    centering.train()
    centering(torch.empty(0, 3), 0.5)   # no masked patches in the batch
    assert torch.equal(centering.center, center)


def test_sinkhorn_balances_prototypes_and_normalises_rows():
    torch.manual_seed(0)
    logits = torch.randn(40, 5) + torch.tensor([3.0, 0, 0, 0, 0])   # one dominant prototype
    q = SinkhornKnopp(5, num_iterations=50)(logits, 1.0)
    torch.testing.assert_close(q.sum(dim=1), torch.ones(40))
    torch.testing.assert_close(q.sum(dim=0), torch.full((5,), 8.0), rtol=1e-3, atol=1e-3)
    assert SinkhornKnopp(5)(torch.empty(0, 5), 1.0).shape == (0, 5)


# --- losses ----------------------------------------------------------------------------

def test_dino_loss_averages_all_pairs_except_a_view_with_itself():
    algo = DINOTask(DINOConfig(student_temp=0.5))
    student = torch.randn(4, 3, 6)
    teacher = torch.softmax(torch.randn(2, 3, 6), dim=-1)
    expected = []
    for t in range(2):
        for s in range(4):
            if s != t:
                expected.append(-(teacher[t] * torch.log_softmax(student[s] / 0.5, dim=-1)).sum(-1).mean())
    assert len(expected) == 6
    losses = algo.compute_losses({"student_logits": student, "teacher_probs": teacher}, None)
    torch.testing.assert_close(losses["dino_loss"], torch.stack(expected).mean())


def test_patch_loss_averages_per_image_then_over_images():
    algo, model = _build("ibot")
    masks = torch.zeros(4, TOKENS, dtype=torch.bool)   # 2 global views x batch 2
    masks[0, [1, 5]] = True
    masks[3, [0, 2, 3, 9]] = True
    model.train()
    out = model(_views(batch=2), teacher_temp=0.04, patch_masks=masks)
    assert out["student_patch_logits"].shape == out["teacher_patch_probs"].shape == (6, 12)

    ce = soft_cross_entropy(out["student_patch_logits"], out["teacher_patch_probs"], 0.1)
    expected = (ce[:2].mean() + ce[2:].mean()) / 4   # the two unmasked images count as 0
    torch.testing.assert_close(algo.compute_losses(out, None)["patch_loss"], expected)

    # masked position i is compared with the teacher's *unmasked* token i
    tokens = model.teacher_backbone(torch.cat(_views(batch=2)[:2])).patch_tokens
    probs = torch.softmax(model.teacher_head(tokens[3, 9][None]) / 0.04, dim=-1)   # center is 0 on the first call
    torch.testing.assert_close(out["teacher_patch_probs"][-1:], probs)


@pytest.mark.parametrize("patch_head", [None, HEAD], ids=["shared_head", "own_head"])
def test_every_student_parameter_has_a_gradient_without_masked_patches(patch_head):
    """What DDP requires; an unmasked batch must not make the patch branch disappear."""
    algo, model = _build("ibot", patch_head=patch_head, masker=("block_patch_mask", {"probability": 0.0}))
    out = algo.run_step(model, {"views": _views()})
    assert out.losses["patch_loss"].item() == 0.0
    out.loss.backward()
    assert [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None] == []


def test_koleo_matches_a_direct_computation():
    x = torch.randn(6, 4)
    unit = x / x.norm(dim=-1, keepdim=True)
    nearest = [min((unit[i] - unit[j]).norm().item() for j in range(6) if j != i) for i in range(6)]
    assert koleo_loss(x).item() == pytest.approx(-sum(map(math.log, nearest)) / 6, rel=1e-5)
    duplicates = torch.ones(2, 4, requires_grad=True)
    koleo_loss(duplicates).backward()
    assert torch.isfinite(duplicates.grad).all()
    with pytest.raises(ValueError, match="at least 2"):
        koleo_loss(x[:1])


def test_total_loss_applies_the_weights():
    algo, model = _build("ibot", patch_loss_weight=0.5, koleo_weight=0.1)
    out = algo.run_step(model, {"views": _views()})
    parts = out.losses
    assert set(parts) == {"dino_loss", "patch_loss", "koleo_loss"}
    torch.testing.assert_close(out.loss, parts["dino_loss"] + 0.5 * parts["patch_loss"] + 0.1 * parts["koleo_loss"])


def test_metrics_tell_collapse_from_healthy_targets():
    algo = DINOTask()
    k = 8
    base = {"student_logits": torch.zeros(3, k, k), "student_embeddings": torch.eye(k).expand(2, k, k)}
    healthy = torch.eye(k).expand(2, k, k)               # confident, and different for every image
    uniform = torch.full((2, k, k), 1 / k)
    single = torch.eye(k)[:1].expand(2, k, k)            # confident, but the same for every image
    m = lambda p: algo.compute_metrics({**base, "teacher_probs": p}, None)
    assert m(healthy)["dino_teacher_entropy"] == pytest.approx(0, abs=1e-6)
    assert m(healthy)["dino_marginal_entropy"] == pytest.approx(1, abs=1e-6)
    assert m(healthy)["dino_kl"] == pytest.approx(math.log(k), rel=1e-5)
    assert m(uniform)["dino_teacher_entropy"] == pytest.approx(1, abs=1e-6)
    assert m(uniform)["dino_kl"] == pytest.approx(0, abs=1e-6)
    assert m(single)["dino_marginal_entropy"] == pytest.approx(0, abs=1e-6)


# --- schedules, EMA, resume --------------------------------------------------------------

def test_schedules():
    assert cosine_schedule(0.04, 0.4, 0, 100) == pytest.approx(0.04)
    assert cosine_schedule(0.04, 0.4, 50, 100) == pytest.approx(0.22)
    assert cosine_schedule(0.04, 0.4, 200, 100) == pytest.approx(0.4)
    assert cosine_schedule(0.04, 0.4, 7, None) == 0.04
    assert linear_warmup(0.04, 0.07, 0, 10) == pytest.approx(0.04)
    assert linear_warmup(0.04, 0.07, 5, 10) == pytest.approx(0.055)
    assert linear_warmup(0.04, 0.07, 99, 10) == linear_warmup(0.04, 0.07, 0, 0) == 0.07


def test_teacher_moves_by_exactly_the_ema_formula():
    algo, model = _build("ibot", patch_head=HEAD, base_momentum=0.9, final_momentum=0.9)
    before = [_snapshot(t) for _, t in model._pairs()]
    _train(_trainer(algo, model), [{"views": _views()}], 1)
    for (student, teacher), old in zip(model._pairs(), before):
        new_student = dict(student.named_parameters())
        assert any(not torch.equal(new_student[k], old[k]) for k in new_student)
        for name, p in teacher.named_parameters():
            torch.testing.assert_close(p.detach(), 0.9 * old[name] + 0.1 * new_student[name].detach())
    assert algo.step == 1


def test_resume_equals_an_uninterrupted_run(tmp_path):
    """Covers the teacher, both centers, the schedules and the mask randomness."""
    loader = [{"views": _views(seed=i)} for i in range(4)]
    kwargs = dict(total_steps=4, teacher_temp_warmup_steps=3, freeze_prototypes_steps=1,
                  masker=("block_patch_mask", {"probability": 1.0}))

    torch.manual_seed(0)
    algo_ref, model_ref = _build("ibot", **kwargs)
    _train(_trainer(algo_ref, model_ref), loader, 4)

    torch.manual_seed(0)
    algo_a, model_a = _build("ibot", **kwargs)
    trainer_a = _trainer(algo_a, model_a)
    _train(trainer_a, loader[:2], 2)
    path = Checkpointer(str(tmp_path)).save(trainer_a.state, "ckpt_1.pt")

    torch.manual_seed(123)
    algo_b, model_b = _build("ibot", **kwargs)
    trainer_b = _trainer(algo_b, model_b)
    Checkpointer(str(tmp_path)).load(trainer_b.state, path)
    _train(trainer_b, loader[2:], 4)

    assert algo_b.step == 4
    ref, resumed = _snapshot(model_ref), _snapshot(model_b)
    assert ref["cls_targets.center"].abs().sum() > 0 and ref["patch_targets.center"].abs().sum() > 0
    for key in ref:
        torch.testing.assert_close(resumed[key], ref[key], msg=key)


def test_training_matches_a_standalone_implementation():
    """Step by step against plain PyTorch written after the original main_dino.py: view pairs,
    centering, temperature warmup, prototype freeze (gradient None there), EMA schedule."""
    steps, freeze, lr = 12, 4, 1e-3
    torch.manual_seed(0)
    algo, model = _build(freeze_prototypes_steps=freeze, teacher_temp_warmup_steps=6, base_momentum=0.9)
    loader = [{"views": _views(num_local=3, seed=i)} for i in range(steps)]

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = copy.deepcopy(model.student_backbone)
            self.mlp = copy.deepcopy(model.student_head.mlp)
            self.last = nn.Parameter(model.student_head.prototypes.detach().clone())

        def forward(self, *groups):
            x = torch.cat([self.backbone(torch.cat(g)).pooled for g in groups])
            x = nn.functional.normalize(self.mlp(x), dim=-1)
            return x @ (self.last / self.last.norm(dim=1, keepdim=True)).T

    student = Reference()
    teacher = copy.deepcopy(student).requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    center, expected = torch.zeros(12), []
    for it, batch in enumerate(loader):
        views = batch["views"]
        temp = 0.04 + 0.03 * min(it / 6, 1)
        s = (student(views[:2], views[2:]) / 0.1).chunk(5)
        t = teacher(views[:2])
        targets = torch.softmax((t - center) / temp, dim=-1).chunk(2)
        terms = [-(targets[i] * torch.log_softmax(s[j], dim=-1)).sum(-1).mean() for i in range(2) for j in range(5) if i != j]
        loss = sum(terms) / len(terms)
        center = 0.9 * center + 0.1 * t.mean(dim=0)
        optimizer.zero_grad()
        loss.backward()
        if it < freeze:
            student.last.grad = None
        optimizer.step()
        m = 1 - 0.1 * (math.cos(math.pi * it / steps) + 1) / 2
        for p_s, p_t in zip(student.parameters(), teacher.parameters()):
            p_t.mul_(m).add_(p_s.detach(), alpha=1 - m)
        expected.append(loss.item())

    losses = []

    class Record(Hook):
        def after_step(self, state):
            losses.append(state.storage.latest()["total_loss"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainer = Trainer(model, algo, torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0),
                      hooks=algo.hooks() + [Record()], device="cpu")
    _train(trainer, loader, steps)
    assert losses == pytest.approx(expected, abs=1e-4)
    torch.testing.assert_close(model.student_head.prototypes, student.last, atol=1e-4, rtol=1e-3)


def test_evaluation_changes_no_state():
    algo, model = _build("ibot")
    trainer = _trainer(algo, model)
    before = _snapshot(model)
    results = trainer.evaluate([{"views": _views()}])
    assert {"dino_kl", "dino_teacher_entropy", "total_loss"} <= set(results)
    assert all(torch.equal(v, before[k]) for k, v in _snapshot(model).items())


def test_bf16_matches_fp32_closely():
    torch.manual_seed(0)
    algo, model = _build(koleo_weight=0.1)
    model.eval()
    batch = {"views": _views()}
    full = algo.run_step(model, batch).loss
    with torch.autocast("cpu", dtype=torch.bfloat16):
        half = algo.run_step(model, batch).loss
    assert half.item() == pytest.approx(full.item(), rel=0.05)


def test_mask_token_is_not_weight_decayed():
    _, model = _build("ibot")
    optimizer = Optimizer.create("adamw", model, lr=1e-3, weight_decay=0.1, param_groups=ParamGroupConfig())
    group = next(g for g in optimizer.param_groups if any(p is model.mask_token for p in g["params"]))
    assert group["weight_decay"] == 0.0


def test_pretrained_weights_come_from_the_teacher_by_default(tmp_path):
    algo, model = _build()
    trainer = _trainer(algo, model)
    _train(trainer, [{"views": _views()}], 1)
    path = Checkpointer(str(tmp_path)).save(trainer.state, "ckpt_0.pt")
    same = lambda a, b: all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert not same(model.teacher_backbone, model.student_backbone)
    assert same(Backbone.create(VIT[0], weights=path, **VIT[1]), model.teacher_backbone)
    assert same(Backbone.create(VIT[0], weights=path, weights_prefix="student_backbone.", **VIT[1]), model.student_backbone)


def test_after_optimizer_step_rejects_another_model():
    class _State:
        model = nn.Linear(2, 2)
        max_iter = 1

    with pytest.raises(TypeError, match="expects a DINOModel"):
        DINOTask().after_optimizer_step(_State())
