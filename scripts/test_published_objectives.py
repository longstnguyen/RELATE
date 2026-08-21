#!/usr/bin/env python3
"""Equation tests bound to pinned author-source files."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from xir.training.published_objectives import (
    anchored_pairdistill_loss,
    cosine_distance,
    drdecr_greedy_token_mse,
    drdecr_representation_stage,
    drdecr_relevance_kd,
    language_correlation_loss,
    pairdistill_loss,
)


PINS = {
    Path("external/PairDistill/ColBERT/colbert/training/training.py"):
        "cb9fed8aee4c9e20181cf94ca8f1642534567c4f7469db6993cb53f2c438954a",
    Path("external/PairDistill/ColBERT/train.py"):
        "38f7a624fb8151e5baab4bf1d7f48b49bc63c62eb8d75547a8fff53fed00f3db",
    Path("external/lancer/train_mdpr_lancer_cor.py"):
        "700affa0fe08c2e2cdf8d5595872bdb547858c2618d8de3f54ccfa032c76812b",
    Path("external/primeqa/primeqa/ir/dense/colbert_top/colbert/training/training.py"):
        "845f2de1f0afc1f85898ad884bab348855aea63d53fbc99c4774f3fc7ee96e2b",
    Path("external/primeqa/extensions/drdecr/README.md"):
        "e537a84868e7864e415e8cb63e9629d2798e3bf8cbd7a497d11cc0698a105ebd",
    Path("external/primeqa/extensions/drdecr/script/create_PC.sh"):
        "21b2736a7d497789a33c9b051ad92749a79567343e9612f5d345bdb617ff39cc",
}


def check_pins() -> None:
    for path, expected in PINS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, (path, actual, expected)


def main() -> None:
    check_pins()
    generator = torch.Generator().manual_seed(20260813)

    # Official PairDistill loops over pairs and applies KL to [p, 1-p], where
    # its serialized pair score is log(p). Our manifest stores a teacher logit
    # margin, so exp(logsigmoid(margin)) == sigmoid(margin).
    student = torch.randn(5, 2, generator=generator, requires_grad=True)
    margins = torch.randn(5, generator=generator)
    reference_terms = []
    for row, margin in zip(student, margins):
        probability = math.exp(float(F.logsigmoid(margin)))
        reference_terms.append(F.kl_div(
            F.log_softmax(row, dim=-1).unsqueeze(0),
            torch.tensor([[probability, 1.0 - probability]]),
            reduction="batchmean",
        ))
    reference_pair = torch.stack(reference_terms).mean()
    ours_pair = pairdistill_loss(student, margins)
    torch.testing.assert_close(ours_pair, reference_pair, rtol=1e-6, atol=1e-7)
    ranking_anchor = torch.tensor(0.7, requires_grad=True)
    ours_anchored = anchored_pairdistill_loss(ranking_anchor, ours_pair, 3.0)
    torch.testing.assert_close(ours_anchored, ranking_anchor + 3.0 * reference_pair)

    features = torch.randn(20, 11, generator=generator, requires_grad=True)
    labels = F.one_hot(torch.arange(20) % 2, num_classes=2).float()
    centered_f = features - features.mean(0, keepdim=True)
    centered_l = labels - labels.mean(0, keepdim=True)
    covariance = centered_f.t().matmul(centered_l) / (features.size(0) - 1)
    reference_lancer = (
        covariance / (torch.sqrt(
            torch.var(features, dim=0, keepdim=True).t()
            * torch.var(labels, dim=0, keepdim=True)
        ) + 1e-5)
    ).abs().mean()
    ours_lancer = language_correlation_loss(features, labels)
    torch.testing.assert_close(ours_lancer, reference_lancer)

    student_scores = torch.randn(7, 9, generator=generator, requires_grad=True)
    teacher_scores = torch.randn(7, 9, generator=generator)
    reference_kd = F.kl_div(
        F.log_softmax(student_scores / 2.0, dim=-1),
        F.softmax(teacher_scores / 2.0, dim=-1), reduction="batchmean",
    ) * 4.0
    ours_kd = drdecr_relevance_kd(student_scores, teacher_scores, 2.0)
    torch.testing.assert_close(ours_kd, reference_kd)

    student_tokens = torch.randn(3, 5, 4, generator=generator, requires_grad=True)
    teacher_tokens = torch.randn(3, 6, 4, generator=generator)
    reference_distance = 1.0 - teacher_tokens.matmul(student_tokens.transpose(1, 2)) / (
        torch.norm(teacher_tokens, dim=-1).unsqueeze(2)
        * torch.norm(student_tokens, dim=-1).unsqueeze(1) + 1e-8
    )
    torch.testing.assert_close(cosine_distance(student_tokens, teacher_tokens), reference_distance)
    token_loss = drdecr_greedy_token_mse(
        student_tokens, teacher_tokens,
        torch.tensor([[1, 1, 1, 1, 0]] * 3),
        torch.tensor([[1, 1, 1, 1, 1, 0]] * 3),
    )
    passage_loss = torch.tensor(0.375, requires_grad=True)
    representation_stage = drdecr_representation_stage(
        token_loss, passage_loss, 0.5
    )
    torch.testing.assert_close(
        representation_stage, 0.5 * token_loss + 0.5 * passage_loss
    )

    total = ours_anchored + ours_lancer + ours_kd + representation_stage
    total.backward()
    for tensor in (student.grad, features.grad, student_scores.grad, student_tokens.grad):
        assert tensor is not None and torch.isfinite(tensor).all()
    assert ranking_anchor.grad is not None and torch.isfinite(ranking_anchor.grad)
    assert passage_loss.grad is not None and torch.isfinite(passage_loss.grad)
    print("PASS anchored PairDistill/LANCER/DR.DECR equations and finite gradients")


if __name__ == "__main__":
    main()
