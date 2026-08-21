#!/usr/bin/env python
"""Unit tests for the locked mean-angular-scale RELATE control."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xir.training.train_adapter_on_retriever_scale import (
    relational_loss_with_target,
)


def main() -> None:
    torch.manual_seed(271828)
    teacher = F.normalize(torch.randn(8, 13), dim=-1)
    student = F.normalize(torch.randn(8, 13), dim=-1).requires_grad_(True)

    rng_before = torch.random.get_rng_state().clone()
    scale_loss = relational_loss_with_target(student, teacher, "mean-scale")
    rng_after = torch.random.get_rng_state()
    assert torch.equal(rng_before, rng_after), "control must consume no RNG"

    off = ~torch.eye(len(teacher), dtype=torch.bool)
    student_gram = student @ student.t()
    teacher_gram = teacher @ teacher.t()
    expected = F.mse_loss(
        student_gram[off].mean(), teacher_gram[off].mean()
    )
    assert torch.allclose(scale_loss, expected)

    # Any teacher Gram with the same off-diagonal mean must produce the same
    # target.  This is the invariant that distinguishes the control from full
    # RELATE and from the cyclic full-matrix target.
    shifted = teacher.roll(shifts=1, dims=0)
    shifted_loss = relational_loss_with_target(student, shifted, "mean-scale")
    assert torch.allclose(scale_loss, shifted_loss, atol=1e-7, rtol=1e-7)

    scale_loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().sum().item() > 0
    print("PASS: mean-scale control invariant and gradient")


if __name__ == "__main__":
    main()
