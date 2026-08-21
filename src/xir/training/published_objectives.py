"""Audited objective primitives for explicitly labeled matched ports.

These functions preserve the published loss equation while the surrounding
training contract (frozen XLM-R retriever, target adapter, common data/budget)
is intentionally ours. They therefore support ``METHOD-style`` labels, never
an author-native label.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pairdistill_loss(
    student_pair_scores: torch.Tensor,
    teacher_margin: torch.Tensor,
) -> torch.Tensor:
    """PairDistill KL for one positive/negative pair per query.

    ``student_pair_scores`` is ``[batch, 2]`` in positive/negative order.
    A teacher score difference is converted to the corresponding Bernoulli
    preference probability. This is algebraically the official two-candidate
    KL objective; the teacher producing the margin belongs to the resource
    manifest and is recorded separately.
    """
    if student_pair_scores.ndim != 2 or student_pair_scores.size(1) != 2:
        raise ValueError("PairDistill expects [batch, 2] student scores")
    teacher_margin = teacher_margin.float().view(-1)
    if teacher_margin.numel() != student_pair_scores.size(0):
        raise ValueError("teacher-margin batch mismatch")
    positive = torch.sigmoid(teacher_margin)
    target = torch.stack((positive, 1.0 - positive), dim=-1)
    return F.kl_div(
        F.log_softmax(student_pair_scores.float(), dim=-1),
        target,
        reduction="batchmean",
    )


def anchored_pairdistill_loss(
    ranking_loss: torch.Tensor,
    pair_loss: torch.Tensor,
    pair_loss_alpha: float = 3.0,
) -> torch.Tensor:
    """PairDistill-style add-on under the matched retrieval anchor.

    The pinned author recipe sets ``only_pair_loss=False`` and adds the
    pairwise KL to its ordinary ColBERT retrieval objective with weight 3.
    The matched port uses its common in-batch explicit-negative CE as that
    retrieval anchor; a pair-loss-only port is invalid because it omits the
    author recipe's global ranking constraint and admits collapsed solutions.
    """
    if ranking_loss.ndim != 0 or pair_loss.ndim != 0:
        raise ValueError("anchored PairDistill expects scalar losses")
    if pair_loss_alpha <= 0:
        raise ValueError("PairDistill alpha must be positive")
    return ranking_loss + pair_loss_alpha * pair_loss


def language_correlation_loss(
    features: torch.Tensor,
    language_labels: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LANCER absolute feature/language Pearson-correlation penalty."""
    if features.ndim != 2 or language_labels.ndim != 2:
        raise ValueError("features and language_labels must both be matrices")
    if features.size(0) != language_labels.size(0) or features.size(0) < 2:
        raise ValueError("invalid LANCER batch")
    labels = language_labels.float()
    centered_features = features.float() - features.float().mean(0, keepdim=True)
    centered_labels = labels - labels.mean(0, keepdim=True)
    var_features = torch.var(features.float(), dim=0, keepdim=True)
    var_labels = torch.var(labels, dim=0, keepdim=True)
    covariance = centered_features.t().matmul(centered_labels) / (features.size(0) - 1)
    correlation = covariance / (
        torch.sqrt(var_features.t() * var_labels) + eps
    )
    return correlation.abs().mean()


def drdecr_relevance_kd(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """DR.DECR relevance-stage KL with the official T^2 scaling."""
    if student_scores.shape != teacher_scores.shape:
        raise ValueError("student/teacher relevance shapes differ")
    return F.kl_div(
        F.log_softmax(student_scores.float() / temperature, dim=-1),
        F.softmax(teacher_scores.float() / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature * temperature


def drdecr_representation_stage(
    query_loss: torch.Tensor,
    passage_loss: torch.Tensor,
    query_weight: float = 0.5,
) -> torch.Tensor:
    """Combine the two representation-distillation branches in DR.DECR.

    The pinned PrimeQA recipe passes ``--query_weight 0.5`` and computes both
    the query-representation MSE and the passage-representation MSE.  Keeping
    this composition in a tested primitive prevents a query-only port from
    silently dropping half of the published stage again.
    """
    if query_loss.ndim != 0 or passage_loss.ndim != 0:
        raise ValueError("DR.DECR representation losses must be scalars")
    if not 0.0 <= query_weight <= 1.0:
        raise ValueError("DR.DECR query weight must be in [0, 1]")
    return query_weight * query_loss + (1.0 - query_weight) * passage_loss


def cosine_distance(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Token cosine distance matrix used by the DR.DECR greedy aligner."""
    product = teacher.matmul(student.transpose(1, 2))
    student_norm = torch.norm(student, p=2, dim=-1)
    teacher_norm = torch.norm(teacher, p=2, dim=-1)
    denom = teacher_norm.unsqueeze(2) * student_norm.unsqueeze(1)
    return 1.0 - product / (denom + 1e-8)


def drdecr_greedy_token_mse(
    student: torch.Tensor,
    teacher: torch.Tensor,
    student_mask: torch.Tensor,
    teacher_mask: torch.Tensor,
) -> torch.Tensor:
    """Greedy one-to-one cross-lingual token matching followed by MSE.

    PrimeQA's native DR.DECR stage greedily aligns token representations before
    representation MSE. The matched target-module port applies that equation
    independently to query and passage tokens and excludes padding; this
    padding/document treatment is an explicit deviation from the native
    implementation and is recorded in the port manifest.
    """
    if student.ndim != 3 or teacher.ndim != 3:
        raise ValueError("token tensors must be [batch, length, dim]")
    losses = []
    for batch_index in range(student.size(0)):
        s = student[batch_index][student_mask[batch_index].bool()]
        t = teacher[batch_index][teacher_mask[batch_index].bool()]
        count = min(s.size(0), t.size(0))
        if count == 0:
            continue
        distance = 1.0 - F.normalize(t.float(), dim=-1).matmul(
            F.normalize(s.float(), dim=-1).t()
        )
        pairs = []
        # PrimeQA performs the greedy selection on a detached NumPy array.
        # Do the same selection on CPU to avoid one CUDA synchronization per
        # token while retaining gradients through the subsequently indexed
        # student tensors.
        selection = distance.detach().cpu()
        available_t = torch.ones(t.size(0), dtype=torch.bool)
        available_s = torch.ones(s.size(0), dtype=torch.bool)
        # Selection is non-differentiable in the native greedy routine too;
        # gradients flow through the chosen student representations in MSE.
        for _ in range(count):
            masked = selection.masked_fill(~available_t[:, None], torch.inf)
            masked = masked.masked_fill(~available_s[None, :], torch.inf)
            flat = int(masked.argmin().item())
            ti, si = divmod(flat, s.size(0))
            pairs.append((ti, si))
            available_t[ti] = False
            available_s[si] = False
        teacher_indices = torch.tensor([p[0] for p in pairs], device=t.device)
        student_indices = torch.tensor([p[1] for p in pairs], device=s.device)
        losses.append(F.mse_loss(s[student_indices].float(), t[teacher_indices].float()))
    if not losses:
        raise ValueError("no valid tokens for DR.DECR representation loss")
    return torch.stack(losses).mean()
