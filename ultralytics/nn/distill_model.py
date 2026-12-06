# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.torch_utils import copy_attr

from .tasks import load_checkpoint


class FeatureHook:
    """Picklable forward hook that stores layer output into a shared dict."""

    def __init__(self, feat_dict: dict, idx: int) -> None:
        """Initialize the hook with the shared feature dict and the layer index to store outputs under."""
        self.feat_dict = feat_dict
        self.idx = idx

    def __call__(self, module: nn.Module, inputs: tuple, output) -> None:
        """Store the layer's forward output into the shared feature dict under its index.

        The output is a tensor for neck layers but a tuple/dict for the Detect head, so it is left untyped.
        """
        self.feat_dict[self.idx] = output


class PreActivationHook(FeatureHook):
    """Forward hook for a Conv's BatchNorm that stores a copy of its output, the pre-activation feature."""

    def __call__(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Store a clone of the BatchNorm output, because the Conv's in-place activation overwrites it next."""
        self.feat_dict[self.idx] = output.clone()


def channel_wise_divergence(student_feat: torch.Tensor, teacher_feat: torch.Tensor, tau: float) -> torch.Tensor:
    """Channel-wise distillation loss (Shu et al., "Channel-wise Knowledge Distillation for Dense Prediction", ICCV 2021).

    Each channel of a feature map is turned into a probability distribution over its spatial positions with a softmax at
    temperature `tau`; the student's distribution is matched to the teacher's with the KL divergence KL(teacher||student).
    The result is scaled by tau**2 and averaged over images and channels.

    Args:
        student_feat (torch.Tensor): Student feature of shape (N, C, H, W), already projected to the teacher width.
        teacher_feat (torch.Tensor): Teacher feature of the same shape.
        tau (float): Softmax temperature.

    Returns:
        (torch.Tensor): Scalar loss.
    """
    n, c = teacher_feat.shape[:2]
    s = student_feat.float().reshape(n * c, -1) / tau
    t = teacher_feat.float().reshape(n * c, -1) / tau
    t_log = t.log_softmax(dim=1)
    kl = (t_log.exp() * (t_log - s.log_softmax(dim=1))).sum()
    return kl * tau**2 / (n * c)


class DistillationModel(nn.Module):
    """YOLO knowledge distillation model.

    This class wraps a teacher-student pair for knowledge distillation training. Features are extracted from both models
    via forward hooks for distillation.

    Attributes:
        teacher_model (nn.Module): Frozen teacher model providing features.
        student_model (nn.Module): Trainable student model being distilled.
        feats_idx (list): Layer indices for feature extraction.
        projector (nn.ModuleList): MLP projector aligning student features to teacher dimensions.
        dis (float): Distillation loss weight factor.

    Methods:
        get_distill_layers: Auto-detect distillation feature layers from the Detect head.
        forward: Run the student model, or compute the combined loss when given a training batch.
        loss: Compute combined detection and distillation loss.
        loss_sl2: Compute score-weighted L2 distillation loss for a feature pair.
        decouple_outputs: Normalize teacher/student head outputs across train/val formats.
        train: Set training mode while keeping teacher frozen.

    Examples:
        Train a student model with knowledge distillation from a larger teacher (the trainer builds the
        DistillationModel internally when the ``distill_model`` argument is set)
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")
        >>> model.train(data="coco8.yaml", distill_model="yolo26s.pt")
    """

    distill_loss_names = ("dis_loss",)

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize the distillation model with teacher, student, and feature extraction hooks.

        Args:
            teacher_model (str | Path | nn.Module): Teacher model checkpoint path or module.
            student_model (nn.Module): Student model module to be trained.
        """
        super().__init__()
        ch = student_model.yaml.get("channels", 3)
        if isinstance(teacher_model, (str, Path)):
            teacher_model = load_checkpoint(teacher_model)[0]
            if teacher_model.yaml.get("channels", 3) != ch:
                weights = teacher_model
                teacher_model = type(weights)(weights.yaml.copy(), ch=ch, nc=weights.yaml["nc"], verbose=False)
                teacher_model.load(weights)
        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.student_model = student_model
        self.feats_idx = self.get_distill_layers(student_model)

        # Hook-based feature capture: identical for teacher and student
        self._teacher_feats: dict[int, torch.Tensor] = {}
        self._student_feats: dict[int, torch.Tensor] = {}
        self._teacher_hooks: list = []
        self._student_hooks: list = []
        self._register_feature_hooks()

        # Get feature dimensions via dummy forward pass (hooks capture outputs)
        imgsz = student_model.args.imgsz
        student_model.eval()
        with torch.no_grad():
            im = torch.zeros(2, ch, imgsz, imgsz, device=device)
            teacher_model(im)
            student_model(im)
        student_model.train()
        teacher_output = [self._teacher_feats[idx] for idx in self.feats_idx]
        student_output = [self._student_feats[idx] for idx in self.feats_idx]

        copy_attr(self, student_model)
        self.dis = self.student_model.args.dis
        projectors = []
        for student_out, teacher_out in zip(student_output[:-1], teacher_output[:-1]):
            student_dim = self.decouple_outputs(student_out).shape[1]
            teacher_dim = self.decouple_outputs(teacher_out).shape[1]
            projectors.append(
                nn.Sequential(
                    nn.Conv2d(student_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(teacher_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                )
            )
        self.projector = nn.ModuleList(projectors).to(device)

    def __getstate__(self):
        """Return a copy of state for pickling without captured features or hook handles.

        Clears the feature dicts in place (rather than replacing the attributes) because the registered
        FeatureHooks share these exact dict objects; otherwise a deepcopy/pickle of a mid-training model would
        still reach the hook-held tensors (which carry grad_fn and cannot be deep-copied).
        """
        self._teacher_feats.clear()
        self._student_feats.clear()
        state = self.__dict__.copy()
        state["_teacher_hooks"] = []
        state["_student_hooks"] = []
        return state

    def __setstate__(self, state):
        """Clear stale features and hooks, and re-register forward hooks after unpickling."""
        self.__dict__.update(state)
        self._teacher_feats = {}
        self._student_feats = {}
        self._register_feature_hooks()

    def _remove_feature_hooks(self) -> None:
        """Remove any previously registered feature-capture hooks."""
        for handle in self._student_hooks:
            handle.remove()
        self._student_hooks.clear()
        if self.teacher_model is not None:
            for handle in self._teacher_hooks:
                handle.remove()
            self._teacher_hooks.clear()

    @staticmethod
    def _clear_feature_hooks(module: nn.Module) -> None:
        """Remove any FeatureHook instances from a module's forward hooks."""
        for handle_id, hook in list(module._forward_hooks.items()):
            if isinstance(hook, FeatureHook):
                del module._forward_hooks[handle_id]

    def _register_feature_hooks(self) -> None:
        """Register feature-capture hooks, removing stale FeatureHook instances first."""
        self._remove_feature_hooks()
        for idx in self.feats_idx:
            self._clear_feature_hooks(self.student_model.model[idx])
            self._student_hooks.append(
                self.student_model.model[idx].register_forward_hook(FeatureHook(self._student_feats, idx))
            )
            if self.teacher_model is not None:
                self._clear_feature_hooks(self.teacher_model.model[idx])
                self._teacher_hooks.append(
                    self.teacher_model.model[idx].register_forward_hook(FeatureHook(self._teacher_feats, idx))
                )

    @staticmethod
    def get_distill_layers(model: nn.Module) -> list[int]:
        """Auto-detect distillation feature layers from the model's Detect head.

        Returns the Detect head's input layer indices plus the head layer index itself.
        E.g. YOLO26 -> [16, 19, 22, 23], YOLOv8 -> [15, 18, 21, 22].
        """
        for m in model.model:
            if isinstance(m, Detect):
                return [*list(m.f), m.i]
        raise ValueError("No Detect head found in model")

    def load_distill_modules(self, src: DistillationModel) -> None:
        """Load the trainable distillation-only modules (projector, adapters) from another instance of this class.

        Args:
            src (DistillationModel): Instance (e.g. a checkpoint EMA) whose distillation modules are copied.
        """
        for name, module in self.named_children():
            if name not in {"teacher_model", "student_model"}:
                module.load_state_dict(getattr(src, name).state_dict())

    def _freeze_teacher(self):
        """Keep teacher fixed for distillation."""
        if self.teacher_model is None:
            return
        self.teacher_model.eval()
        for v in self.teacher_model.parameters():
            if v.requires_grad:
                v.requires_grad = False

    def train(self, mode: bool = True):
        """Set model train mode while keeping teacher frozen in eval mode."""
        super().train(mode)
        self._freeze_teacher()
        return self

    def forward(self, x, *args, **kwargs):
        """Forward pass through the student model."""
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.student_model.predict(x, *args, **kwargs)

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not self.training:  # for loss calculation during validation while training
            if preds is None:
                preds = self.student_model(batch["img"])
            regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)
            loss_distill = regular_loss.new_zeros(len(self.distill_loss_names))
            return torch.cat([regular_loss, loss_distill]), torch.cat([regular_loss_detach, loss_distill])

        # Clear feature dicts before forward passes
        self._teacher_feats.clear()
        self._student_feats.clear()

        with torch.no_grad():
            self.teacher_model(batch["img"])  # hooks capture teacher features
        preds = self.student_model(batch["img"])  # hooks capture student features

        regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)
        loss_distill = self.distill_loss()
        distill_loss_detach = loss_distill.detach()
        loss_distill = loss_distill * batch["img"].shape[0]
        return torch.cat([regular_loss, loss_distill]), torch.cat([regular_loss_detach, distill_loss_detach])

    def distill_loss(self) -> torch.Tensor:
        """Compute the score-weighted feature L2 loss from the features captured in the last forward passes.

        Returns:
            (torch.Tensor): Weighted distillation loss of shape (1,), one entry per name in `distill_loss_names`.
        """
        teacher_head_feat = self._teacher_feats[self.feats_idx[-1]]
        teacher_scores = (
            self.decouple_outputs(teacher_head_feat, branch="one2many")["scores"]
            + self.decouple_outputs(teacher_head_feat, branch="one2one")["scores"]
        ) / 2
        # neck feature sizes vary per batch (e.g. multi_scale), so split scores by the live teacher feats
        neck_feats = [self._teacher_feats[idx] for idx in self.feats_idx[:-1]]
        parts = torch.split(teacher_scores, [f.shape[-2] * f.shape[-1] for f in neck_feats], dim=-1)
        teacher_scores = tuple(p.sigmoid().max(dim=1, keepdim=True).values for p in parts)
        loss_distill = torch.zeros(1, device=teacher_scores[0].device)
        for i, feat_idx in enumerate(self.feats_idx[:-1]):
            teacher_feat = self.decouple_outputs(self._teacher_feats[feat_idx])
            student_feat = self.projector[i](self.decouple_outputs(self._student_feats[feat_idx]))
            loss_distill += (
                self.loss_sl2(student_feat, teacher_feat, feat_idx=i, teacher_scores=teacher_scores) * self.dis
            )
        return loss_distill

    def cwd_loss(self) -> torch.Tensor:
        """Compute the weighted channel-wise distillation (CWD) loss over the distilled neck levels.

        Student neck features are projected to the teacher width by the same projectors the feature L2 loss uses, then
        each channel is turned into a spatial distribution and matched to the teacher's (see `channel_wise_divergence`).

        Returns:
            (torch.Tensor): Weighted CWD loss of shape (1,).
        """
        loss = torch.zeros(1, device=self.projector[0][0].weight.device)
        for i, feat_idx in enumerate(self.feats_idx[:-1]):
            teacher_feat = self.decouple_outputs(self._teacher_feats[feat_idx])
            student_feat = self.projector[i](self.decouple_outputs(self._student_feats[feat_idx]))
            loss += channel_wise_divergence(student_feat, teacher_feat, self.cwd_tau)
        return loss * self.kd_cwd

    def loss_sl2(
        self, student_feat: torch.Tensor, teacher_feat: torch.Tensor, feat_idx: int, teacher_scores: tuple
    ) -> torch.Tensor:
        """Compute score-weighted L2 distillation loss for a feature pair.

        Args:
            student_feat (torch.Tensor): Student feature tensor of shape (N, C, H, W).
            teacher_feat (torch.Tensor): Teacher feature tensor of shape (N, C, H, W).
            feat_idx (int): Index of the feature level for selecting teacher scores.
            teacher_scores (tuple): Tuple of score tensors for each feature level.

        Returns:
            (torch.Tensor): The computed score-weighted L2 loss.
        """
        teacher_score = teacher_scores[feat_idx]
        n, c = student_feat.shape[:2]
        student_feat = student_feat.view(n, c, -1)
        teacher_feat = teacher_feat.view(n, c, -1)
        mse = F.mse_loss(student_feat, teacher_feat, reduction="none")
        weighted_mse = (mse * teacher_score).sum() / (teacher_score.sum() * c + 1e-9)
        return weighted_mse

    @property
    def criterion(self):
        """Get the criterion from the student model."""
        return self.student_model.criterion

    @criterion.setter
    def criterion(self, value) -> None:
        """Set value for student criterion."""
        self.student_model.criterion = value

    def init_criterion(self):
        """Initialize the loss criterion via the student model."""
        return self.student_model.init_criterion()

    @property
    def end2end(self):
        """Expose student end-to-end mode for validator/predictor control."""
        return getattr(self.student_model, "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Forward end-to-end mode update to the student model."""
        self.student_model.end2end = value

    def set_head_attr(self, **kwargs):
        """Forward head-attribute updates (e.g. max_det, agnostic_nms, end2end) to the student model."""
        self.student_model.set_head_attr(**kwargs)

    def decouple_outputs(self, preds, branch: str = "one2one"):
        """Decouple outputs for teacher/student models.

        This method handles different output formats from YOLO models, including
        tuple outputs (train/val mode), dict outputs with branches (one2one/one2many),
        and direct tensor outputs.

        Args:
            preds (torch.Tensor | tuple | dict): Model predictions in various formats.
            branch (str): Which branch to extract from dict outputs ("one2one" or "one2many").

        Returns:
            (torch.Tensor | dict): The decoupled predictions.
        """
        if isinstance(preds, tuple):  # decouple for val mode
            preds = preds[1]
        if isinstance(preds, dict):
            if branch in preds:
                preds = preds[branch]
        return preds


class CrossKDModel(DistillationModel):
    """CrossKD knowledge distillation model (Wang et al., "CrossKD: Cross-Head Knowledge Distillation", CVPR 2024).

    The student's intermediate detection-head features are fed into the frozen teacher's remaining head stages and the
    resulting cross-head predictions are trained to mimic the teacher's predictions. The student's own head output is
    supervised by the ground truth only, so it never receives conflicting teacher targets.

    Each Detect branch (box and cls) has three stages per level. The student feature is taken after stage
    `kd_head_idx` before its activation, projected to the teacher width by a 1x1 adapter when the widths differ,
    matched to the teacher feature's per-channel mean and std, activated, and passed through the teacher's remaining
    stages. Losses follow the official GFL configuration: a sigmoid quality-focal KD loss on class scores and a KL loss
    on the DFL box distributions weighted by the teacher's max class probability. Both are normalized by the sum of
    that weight.

    Attributes:
        kd_head_idx (int): Head stage (1 or 2) after which student features enter the teacher head.
        kd_cls (float): Classification KD loss weight.
        kd_box (float): Box-distribution KD loss weight.
        adapters (nn.ModuleDict): Per-branch, per-level 1x1 convs aligning student head width to the teacher's.

    Examples:
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo11n.yaml")
        >>> model.train(data="coco8.yaml", distill_model="yolo11x.pt", distill_method="crosskd")
    """

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize CrossKD with head-stage hooks and channel adapters.

        Args:
            teacher_model (str | Path | nn.Module): Teacher model checkpoint path or module.
            student_model (nn.Module): Student model module to be trained.
        """
        args = student_model.args
        if args.kd_head_idx not in {1, 2}:
            raise ValueError(f"kd_head_idx={args.kd_head_idx} is not supported, use 1 or 2")
        self.kd_head_idx = args.kd_head_idx  # set before super().__init__(), which registers hooks that read it
        super().__init__(teacher_model, student_model)
        self.kd_cls, self.kd_box = args.kd_cls, args.kd_box
        self.kd_cwd, self.cwd_tau = args.kd_cwd, args.cwd_tau
        # feature term added to CrossKD: none, the score-weighted L2 loss ("crosskd_feature") or CWD ("crosskd_cwd")
        self.feature_loss = {"crosskd": None, "crosskd_feature": "l2", "crosskd_cwd": "cwd"}[args.distill_method]
        if self.feature_loss is None:
            self.projector = None  # projectors are only needed when a feature loss is combined in

        s_head, t_head = student_model.model[-1], self.teacher_model.model[-1]
        if (s_head.nl, s_head.nc, s_head.reg_max) != (t_head.nl, t_head.nc, t_head.reg_max):
            raise ValueError("CrossKD requires teacher and student heads with equal levels, classes and reg_max")
        if s_head.reg_max < 2:
            raise ValueError("CrossKD distills DFL box distributions and needs reg_max > 1 (e.g. YOLO11, not YOLO26)")
        adapters = {}
        for name in ("boxes", "scores"):
            levels = []
            for i in range(s_head.nl):
                cs, ct = self._student_feats[(name, i)].shape[1], self._teacher_feats[(name, i)].shape[1]
                levels.append(nn.Identity() if cs == ct else nn.Conv2d(cs, ct, kernel_size=1, bias=False))
            adapters[name] = nn.ModuleList(levels)
        self.adapters = nn.ModuleDict(adapters).to(next(student_model.parameters()).device)

    @property
    def distill_loss_names(self) -> tuple[str, ...]:
        """Names of the distillation loss items, matching the order returned by `distill_loss`."""
        feature_names = {None: (), "l2": ("dis_loss",), "cwd": ("cwd_loss",)}
        return ("kdcls_loss", "kdbox_loss") + feature_names[
            getattr(self, "feature_loss", None if self.projector is None else "l2")
        ]

    @staticmethod
    def _head_branches(model: nn.Module) -> dict[str, nn.ModuleList]:
        """Return the one-to-many box and cls branches of a model's Detect head, keyed like its prediction dict."""
        heads = model.model[-1].one2many
        return {"boxes": heads["box_head"], "scores": heads["cls_head"]}

    @staticmethod
    def _stage_conv(stage: nn.Module) -> Conv:
        """Return the Conv whose BatchNorm output is a head stage's pre-activation feature."""
        conv = stage if isinstance(stage, Conv) else stage[-1]
        if not isinstance(conv, Conv):
            raise TypeError(f"CrossKD cannot find the pre-activation Conv of head stage {type(stage).__name__}")
        return conv

    def _register_feature_hooks(self) -> None:
        """Register neck-feature hooks plus hooks on the cut head stage's BatchNorm of both models."""
        super()._register_feature_hooks()
        for model, feats, hooks in (
            (self.student_model, self._student_feats, self._student_hooks),
            (self.teacher_model, self._teacher_feats, self._teacher_hooks),
        ):
            if model is None:  # teacher is stripped from EMA and checkpoints
                continue
            for name, branch in self._head_branches(model).items():
                for i, stages in enumerate(branch):
                    bn = self._stage_conv(stages[self.kd_head_idx - 1]).bn
                    self._clear_feature_hooks(bn)
                    hooks.append(bn.register_forward_hook(PreActivationHook(feats, (name, i))))

    @staticmethod
    def align_scale(student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        """Give each student channel the mean and std of the matching teacher channel over batch and space.

        Args:
            student_feat (torch.Tensor): Student feature of shape (N, C, H, W).
            teacher_feat (torch.Tensor): Teacher feature of the same shape.

        Returns:
            (torch.Tensor): Rescaled student feature in float32.
        """
        dims = (0, 2, 3)
        s, t = student_feat.float(), teacher_feat.float()
        s = (s - s.mean(dims, keepdim=True)) / (s.std(dims, keepdim=True) + 1e-6)
        return s * t.std(dims, keepdim=True) + t.mean(dims, keepdim=True)

    def cross_head_preds(self) -> dict[str, torch.Tensor]:
        """Run the captured student head features through the teacher's remaining head stages.

        Returns:
            (dict[str, torch.Tensor]): Cross-head `boxes` (N, 4 * reg_max, A) and `scores` (N, nc, A) logits.
        """
        cut = self.kd_head_idx - 1
        preds = {}
        for name, branch in self._head_branches(self.teacher_model).items():
            levels = []
            for i, stages in enumerate(branch):
                x = self.adapters[name][i](self._student_feats[(name, i)])
                x = self._stage_conv(stages[cut]).act(self.align_scale(x, self._teacher_feats[(name, i)]))
                for stage in stages[cut + 1 :]:
                    x = stage(x)
                levels.append(x.flatten(2))
            preds[name] = torch.cat(levels, dim=-1)
        return preds

    def distill_loss(self) -> torch.Tensor:
        """Compute the CrossKD losses, plus the L2 feature loss ("crosskd_feature") or the CWD loss ("crosskd_cwd").

        Returns:
            (torch.Tensor): Weighted losses, one entry per name in `distill_loss_names`.
        """
        teacher = self.decouple_outputs(self._teacher_feats[self.feats_idx[-1]], branch="one2many")
        cross = self.cross_head_preds()

        t_prob = teacher["scores"].float().sigmoid()
        weight = t_prob.max(dim=1).values  # (N, A) teacher confidence per anchor
        norm = weight.sum().clamp(min=1.0)
        c_logit = cross["scores"].float()
        focal = (c_logit.sigmoid() - t_prob).abs()  # quality-focal factor, beta=1
        loss_cls = (F.binary_cross_entropy_with_logits(c_logit, t_prob, reduction="none") * focal).sum() / norm

        n, c, a = teacher["boxes"].shape
        t_log = teacher["boxes"].float().view(n, 4, c // 4, a).log_softmax(2)
        c_log = cross["boxes"].float().view(n, 4, c // 4, a).log_softmax(2)
        kl = (t_log.exp() * (t_log - c_log)).sum(2).mean(1)  # (N, A) KL per box side, averaged over the 4 sides
        loss_box = (kl * weight).sum() / norm

        loss = torch.stack([loss_cls * self.kd_cls, loss_box * self.kd_box])
        if self.feature_loss is None:
            return loss
        return torch.cat([loss, super().distill_loss() if self.feature_loss == "l2" else self.cwd_loss()])


class CWDModel(DistillationModel):
    """Channel-wise knowledge distillation (CWD) on the neck features (Shu et al., ICCV 2021).

    Uses the same distilled neck levels and student-to-teacher projectors as the built-in feature distillation, but
    replaces its score-weighted L2 loss with the channel-wise KL divergence of `channel_wise_divergence`.

    Attributes:
        kd_cwd (float): CWD loss weight.
        cwd_tau (float): CWD softmax temperature.

    Examples:
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo11n.yaml")
        >>> model.train(data="coco8.yaml", distill_model="yolo11x.pt", distill_method="cwd")
    """

    distill_loss_names = ("cwd_loss",)

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize CWD distillation with the CWD weight and temperature from the student's args.

        Args:
            teacher_model (str | Path | nn.Module): Teacher model checkpoint path or module.
            student_model (nn.Module): Student model module to be trained.
        """
        super().__init__(teacher_model, student_model)
        self.kd_cwd, self.cwd_tau = student_model.args.kd_cwd, student_model.args.cwd_tau

    def distill_loss(self) -> torch.Tensor:
        """Compute the weighted CWD loss from the features captured in the last forward passes.

        Returns:
            (torch.Tensor): Weighted CWD loss of shape (1,).
        """
        return self.cwd_loss()


DISTILL_METHODS = {
    "feature": DistillationModel,
    "crosskd": CrossKDModel,
    "crosskd_feature": CrossKDModel,
    "cwd": CWDModel,
    "crosskd_cwd": CrossKDModel,
}
