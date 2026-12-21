"""Conservative, source-routed knowledge distillation for the shared student.

Ground-truth instance and partially labelled semantic losses remain authoritative.
An object teacher preserves normalized shared-trunk features on instance images.
Semantic specialists provide soft targets only for their declared source/classes,
where an explicit annotation exists and a confident teacher agrees with it. This
does not manufacture negatives (or pseudo-labels) for unannotated classes or void.
Teachers are training-only objects and are never registered on the student.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

from . import taxonomy as T
from .loss import downsample_target, resize_semantic_logits


def _nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _main_logits(output):
    output = output[0] if isinstance(output, tuple) else output
    if not torch.is_tensor(output) or output.ndim != 4:
        raise ValueError("semantic teachers/student must return NCHW logits (or main, auxiliary)")
    return output


class DistillationLoss:
    """Add teacher consistency to ``train.compute_losses`` without replacing labels.

    ``object_teacher`` exposes ``features(x)`` with the same pyramid shapes as the
    student's shared trunk. Each semantic specification is a mapping containing
    ``model`` (with ``forward_semantic``), nonempty ``sources`` and ``classes``,
    and a unique ``name``. All semantic models use the common eight-class order.

    Confidence is measured at temperature one; soft BCE uses ``temperature`` and
    its conventional squared scaling. Semantic terms are averaged by teacher,
    so adding another specialist does not silently multiply the loss weight.
    The caller must record teacher checkpoint identities and these settings in
    its experiment manifest; teachers must not be serialized into the student.
    """

    def __init__(self, object_teacher=None, semantic_teachers=(), *, object_weight=0.1,
                 semantic_weight=0.25, temperature=2.0, confidence=0.9):
        self.object_weight = _nonnegative(object_weight, "object_weight")
        self.semantic_weight = _nonnegative(semantic_weight, "semantic_weight")
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.confidence = float(confidence)
        if not math.isfinite(self.confidence) or not 0.5 < self.confidence <= 1:
            raise ValueError("confidence must be greater than 0.5 and at most 1")
        self.object_teacher = self._freeze(object_teacher) if object_teacher is not None else None
        if self.object_teacher is not None and not callable(getattr(self.object_teacher, "features", None)):
            raise ValueError("object_teacher must expose features(x)")
        self.semantic_teachers = []
        names = set()
        for spec in semantic_teachers:
            if not isinstance(spec, Mapping):
                raise ValueError("each semantic teacher specification must be a mapping")
            name = spec.get("name")
            sources, classes = spec.get("sources"), spec.get("classes")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("semantic teacher names must be nonempty and unique")
            if (not isinstance(sources, Sequence) or isinstance(sources, str) or not sources
                    or any(not isinstance(source, str) or not source for source in sources)
                    or len(set(sources)) != len(sources)):
                raise ValueError("semantic teacher sources must be unique nonempty strings")
            if (not isinstance(classes, Sequence) or isinstance(classes, str) or not classes
                    or any(type(k) is not int or not 0 <= k < T.N_SEM for k in classes)
                    or len(set(classes)) != len(classes)):
                raise ValueError("semantic teacher classes must be unique common-taxonomy indices")
            teacher = spec.get("model")
            if not callable(getattr(teacher, "forward_semantic", None)):
                raise ValueError("semantic teacher must expose forward_semantic(x)")
            self.semantic_teachers.append({"model": self._freeze(teacher), "sources": frozenset(sources),
                                           "classes": tuple(classes), "name": name})
            names.add(name)
        self._placed_devices = {}

    def policy(self):
        """JSON-safe loss policy; orchestration additionally binds checkpoint hashes."""
        return {"protocol": "source_routed_groundtruth_agreement_distillation_v1",
                "object_weight": self.object_weight, "semantic_weight": self.semantic_weight,
                "temperature": self.temperature, "confidence": self.confidence,
                "object_target": "channel_normalized_shared_pyramid_features",
                "semantic_target": "sigmoid_soft_bce_temperature_squared",
                "semantic_mask": "declared_source_class_and_explicit_supervision_nonvoid_confident_gt_agreement",
                "unannotated_classes": "excluded", "teachers": "frozen_eval_no_grad",
                "object_teacher": self.object_teacher is not None,
                "semantic_teachers": [{"name": spec["name"], "sources": sorted(spec["sources"]),
                                       "classes": list(spec["classes"])} for spec in self.semantic_teachers]}

    @staticmethod
    def _freeze(model):
        if not isinstance(model, torch.nn.Module):
            raise ValueError("teachers must be torch modules")
        model.requires_grad_(False)
        # Clear any residual training gradients before using a checkpoint as teacher.
        for parameter in model.parameters():
            parameter.grad = None
        return model.eval()

    def _ready(self, teacher, device):
        device = torch.device(device)
        if self._placed_devices.get(id(teacher)) != device:
            teacher.to(device)
            self._placed_devices[id(teacher)] = device
        # External callers may have recursively toggled a teacher back to train.
        teacher.eval()
        return teacher

    @staticmethod
    def _nonempty(batch):
        return batch if batch is not None and batch["img"].shape[0] else None

    @staticmethod
    def _zero(model, device):
        for parameter in model.parameters():
            if parameter.requires_grad:
                return parameter.reshape(-1)[:1].sum() * 0
        return torch.zeros((), device=device)

    def _object_loss(self, context, device):
        images = context["instance_images"]
        student_features = context["instance_features"]
        teacher = self._ready(self.object_teacher, device)
        with torch.no_grad():
            teacher_features = teacher.features(images)
        if not isinstance(student_features, (list, tuple)) or not student_features:
            raise ValueError("object distillation requires a nonempty feature pyramid")
        if len(student_features) != len(teacher_features):
            raise ValueError("object teacher and student feature pyramid lengths differ")
        terms = []
        for student, target in zip(student_features, teacher_features):
            if student.ndim != 4 or student.shape != target.shape:
                raise ValueError("object teacher and student feature shapes must match")
            # Normalize channel vectors at every spatial location; sum channels
            # before averaging so the loss scale is independent of channel width.
            a, b = F.normalize(student.float(), dim=1), F.normalize(target.float(), dim=1)
            terms.append((a - b).square().sum(dim=1).mean())
        return torch.stack(terms).mean()

    def _semantic_loss(self, model, batch, context, device):
        images = context["semantic_images"]
        target = batch["sem"].to(device)
        supervised = batch["supervised"].to(device=device, dtype=torch.bool)
        sources = batch["source"]
        if target.ndim != 3 or target.shape[0] != images.shape[0]:
            raise ValueError("semantic targets must have BHW shape matching the image batch")
        if supervised.shape != (images.shape[0], T.N_SEM) or len(sources) != images.shape[0]:
            raise ValueError("semantic supervision/source metadata must match the common-taxonomy batch")
        size = (target.shape[1] // 4, target.shape[2] // 4)
        if min(size) <= 0:
            raise ValueError("semantic target dimensions must be at least four")
        # Source routing happens before teacher inference, including the empty case.
        routed = [(spec, [i for i, source in enumerate(sources) if source in spec["sources"]])
                  for spec in self.semantic_teachers]
        routed = [(spec, indices) for spec, indices in routed if indices]
        if not routed:
            return self._zero(model, device), {}, 0
        logits = _main_logits(context["semantic_logits"])
        if logits.shape[:2] != (images.shape[0], T.N_SEM):
            raise ValueError("student semantic logits must use the common eight-class taxonomy")
        logits = resize_semantic_logits(logits, size).float()
        target = downsample_target(target, size)
        terms, counts, total_count = [], {}, 0
        for spec, indices in routed:
            indices = torch.tensor(indices, device=device, dtype=torch.long)
            classes = torch.tensor(spec["classes"], device=device, dtype=torch.long)
            teacher = self._ready(spec["model"], device)
            with torch.no_grad():
                teacher_logits = _main_logits(teacher.forward_semantic(images.index_select(0, indices)))
                if teacher_logits.shape[:2] != (len(indices), T.N_SEM):
                    raise ValueError("semantic teacher logits must use the common eight-class taxonomy")
                teacher_logits = resize_semantic_logits(teacher_logits, size).float().index_select(1, classes)
                probability = teacher_logits.sigmoid()
                known = target.index_select(0, indices)
                truth = known[:, None] == classes[None, :, None, None]
                valid = (supervised.index_select(0, indices).index_select(1, classes)[:, :, None, None]
                         & (known[:, None] != T.IGNORE))
                confident_agreement = ((truth & (probability >= self.confidence))
                                       | (~truth & (probability <= 1 - self.confidence)))
                mask = valid & confident_agreement & torch.isfinite(teacher_logits)
                count = int(mask.sum().item())
                soft_targets = (teacher_logits / self.temperature).sigmoid()
            counts[spec["name"]] = count
            total_count += count
            if count:
                student = logits.index_select(0, indices).index_select(1, classes)
                # Index first: NaN/Inf teacher logits outside eligible pixels cannot
                # poison the batch through a masked multiplication by zero.
                term = F.binary_cross_entropy_with_logits(student[mask] / self.temperature,
                                                           soft_targets[mask], reduction="mean")
                terms.append(term * self.temperature ** 2)
        return (torch.stack(terms).mean() if terms else logits.sum() * 0), counts, total_count

    def __call__(self, model, instance_batch, semantic_batch, device, w_inst=1.0, w_sem=1.0, pos_weight=None):
        from . import train

        instance_batch, semantic_batch = self._nonempty(instance_batch), self._nonempty(semantic_batch)
        if model is self.object_teacher or any(spec["model"] is model for spec in self.semantic_teachers):
            raise ValueError("the student cannot also be a frozen teacher")
        context = {}
        total, parts = train.compute_losses(model, instance_batch, semantic_batch, device,
                                            w_inst=w_inst, w_sem=w_sem, pos_weight=pos_weight, context=context)
        total = total + self._zero(model, device)
        parts = dict(parts)
        if self.object_teacher is not None and self.object_weight and instance_batch is not None:
            term = self._object_loss(context, device)
            total = total + self.object_weight * term
            parts["distillation_object"] = float(term.detach())
        if self.semantic_teachers and self.semantic_weight and semantic_batch is not None:
            term, counts, count = self._semantic_loss(model, semantic_batch, context, device)
            total = total + self.semantic_weight * term
            parts["distillation_semantic"] = float(term.detach())
            parts["distillation_semantic_pixels"] = count
            parts["distillation_semantic_teacher_pixels"] = counts
        return total, parts
