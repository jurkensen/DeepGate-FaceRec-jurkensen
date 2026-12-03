"""Online triplet mining strategies including Semi-Hard negative selection."""

from typing import Literal

import torch


def compute_pairwise_distances(embeddings: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Computes the (B, B) pairwise Euclidean distance matrix for embeddings.

    Args:
        embeddings: Tensor of shape ``(B, d)``.
        squared: If ``True``, returns squared Euclidean distances ``||u - v||^2``.
            If ``False``, returns Euclidean distances ``||u - v||``.

    Returns:
        Pairwise distance matrix of shape ``(B, B)`` with non-negative entries.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D tensor.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2-D tensor, got shape {embeddings.shape}.")
    distances = torch.cdist(embeddings, embeddings)
    return distances.square() if squared else distances


def get_anchor_positive_and_negative_masks(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds boolean masks for valid positive and negative pairs in a batch.

    Args:
        labels: 1-D tensor of shape ``(B,)`` containing integer identity class IDs.

    Returns:
        A tuple ``(pos_mask, neg_mask)`` of ``(B, B)`` boolean tensors:
            - ``pos_mask[i, j]`` is ``True`` iff ``labels[i] == labels[j]`` and ``i != j``.
            - ``neg_mask[i, j]`` is ``True`` iff ``labels[i] != labels[j]``.

    Raises:
        ValueError: If ``labels`` is not a 1-D tensor.

    Notes:
        - **Self-pair exclusion:** Every sample has distance ``0`` to itself, so the
          diagonal ``(i == j)`` must be masked out of ``pos_mask``; otherwise every anchor
          would trivially pair with itself as an effortless positive.
    """
    if labels.ndim != 1:
        raise ValueError(f"labels must be a 1-D tensor, got shape {tuple(labels.shape)}.")

    b = len(labels)
    pos_mask = torch.zeros([b, b], dtype=torch.bool)
    neg_mask = torch.zeros([b, b], dtype=torch.bool)
    for i in range(b):
        for j in range(b):
            pos_mask[i, j] = labels[i] == labels[j] and i != j
            neg_mask[i, j] = labels[i] != labels[j]

    return (pos_mask, neg_mask)


def mine_semi_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online semi-hard negative triplets from a mini-batch.

    Triplets ``(anchor, positive, negative)=(a,p,n)`` are mined by iterating over
    all ordered positive pairs ``(a,p)`` in the provided batch,
    and selecting the negative ``n`` to be the hardest (closest to ``a``)
    among those lying inside the semi-hard margin band:

        D(a, p) < D(a, n) < D(a, p) + margin

    where ``D(., .)`` is the squared Euclidean distance.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.
        margin: Margin threshold ``alpha > 0`` matching ``TripletMarginLoss.margin``.
        fallback: Strategy when no negative lies strictly inside the semi-hard band:
            - ``'hardest'``: Selects the closest negative ``argmin_n D(a, n)`` across all
              negatives in the batch so every ``(a, p)`` pair yields a triplet.
            - ``'none'``: Skips the ``(a, p)`` pair (strict FaceNet semi-hard mining).

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
        is the number of mined triplets. Returns ``(0, d)`` tensors if no valid triplets
        can be formed.

    Raises:
        ValueError: If ``margin <= 0``, ``fallback`` is invalid, or batch dimensions mismatch.

    Notes:
        - **Three regimes of negatives for an anchor-positive pair ``(a, p)``:**
          1. *Hard negatives* (``D(a, n) <= D(a, p)``): Closer to the anchor than the
             positive is. Produces large gradients, which can destabilize early training
             if driven by mislabeled or heavily occluded faces.
          2. *Semi-hard negatives* (``D(a, p) < D(a, n) < D(a, p) + margin``): Further
             than the positive, yet still violating the margin. Provides steady, informative
             gradients without collapse.
          3. *Easy negatives* (``D(a, n) >= D(a, p) + margin``): Already satisfy the margin
             and produce zero loss/gradient in ``TripletMarginLoss``.
        - **Why PK sampling matters:** A batch needs at least two samples per identity
          (``K >= 2``) and at least two distinct identities (``P >= 2``) so that both
          ``pos_mask`` and ``neg_mask`` are non-empty.
        - Using loops here is acceptable.
    """
    if margin <= 0:
        raise ValueError(f"Margin has to be larger than zero, got {margin}.")
    if fallback not in ("hardest", "none"):
        raise ValueError(f"Fallback must be 'hardest' or 'none', got {fallback!r}.")
    if embeddings.ndim != 2 or labels.ndim != 1 or embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Expected embeddings (B, d) and labels (B,), got "
            f"{embeddings.shape} and {labels.shape}."
        )

    distances = compute_pairwise_distances(embeddings, True)
    pos_mask, neg_mask = get_anchor_positive_and_negative_masks(labels)

    b = len(labels)

    anchor_idx: list[int] = []
    positive_idx: list[int] = []
    negative_idx: list[int] = []

    for a in range(b):
        for p in range(b):
            if not pos_mask[a, p]:
                continue

            dist_ap = distances[a, p]
            d = distances[a]
            semi_hard = neg_mask[a] & (d > dist_ap) & (d < dist_ap + margin)

            if semi_hard.any():
                mask = semi_hard
            elif fallback == "hardest" and neg_mask[a].any():
                mask = neg_mask[a]
            else:
                continue

            candidates = mask.nonzero(as_tuple=True)[0]
            n = int(candidates[distances[a, candidates].argmin()].item())

            anchor_idx.append(a)
            positive_idx.append(p)
            negative_idx.append(n)

    def get_embeddings(indices: list[int]) -> torch.Tensor:
        return embeddings[torch.tensor(indices, dtype=torch.int)]

    return (
        get_embeddings(anchor_idx),
        get_embeddings(positive_idx),
        get_embeddings(negative_idx),
    )
