#!/usr/bin/env python
"""Unit tests for the locked cyclic teacher-geometry falsification control."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xir.training.train_adapter_on_retriever import relational_loss_with_target


def main() -> None:
    torch.manual_seed(314159)
    teacher = F.normalize(torch.randn(8, 13), dim=-1)
    student = teacher.clone().requires_grad_(True)

    rng_before = torch.random.get_rng_state().clone()
    true_loss = relational_loss_with_target(student, teacher, "teacher")
    cyclic_loss = relational_loss_with_target(student, teacher, "cyclic-shift")
    rng_after = torch.random.get_rng_state()

    assert torch.equal(rng_before, rng_after), "control must consume no RNG"
    assert true_loss.item() < 1e-12
    assert cyclic_loss.item() > 1e-6

    gram = teacher @ teacher.t()
    shifted = gram.roll(shifts=(1, 1), dims=(0, 1))
    off = ~torch.eye(len(teacher), dtype=torch.bool)
    assert torch.allclose(shifted, shifted.t())
    assert torch.allclose(torch.diagonal(gram), torch.diagonal(shifted))
    assert torch.allclose(
        torch.sort(gram[off]).values,
        torch.sort(shifted[off]).values,
    )
    assert torch.allclose(
        torch.linalg.eigvalsh(gram),
        torch.linalg.eigvalsh(shifted),
        atol=1e-5,
        rtol=1e-5,
    )

    cyclic_loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().sum().item() > 0
    print("PASS: cyclic teacher-geometry control invariants and gradient")


if __name__ == "__main__":
    main()
