"""Joint Subspace Reconstruction Regularization (JSRR)."""


def stable_normalize(x, dim=-1, eps=1e-4):
    work = x.float()
    scale = work.square().sum(dim=dim, keepdim=True).add(eps * eps).sqrt()
    return (work / scale).to(x.dtype)


def JSRR(image, text, shared_basis, valid, eps=1e-6):
    """Return the joint loss and per-visual-token residual norms."""
    image = stable_normalize(image.float(), eps=eps).float()
    text = stable_normalize(text.float(), eps=eps).float()
    shared_basis = shared_basis.float()
    image_reconstruction = (image @ shared_basis) @ shared_basis.transpose(-2, -1)
    text_reconstruction = (text @ shared_basis) @ shared_basis.transpose(-2, -1)
    image_error = (image - image_reconstruction).square().sum(-1)
    text_error = (text - text_reconstruction).square().sum(-1)
    text_weight = valid.to(text_error.dtype)
    image_energy = image_error.mean()
    text_energy = (text_weight * text_error).sum() / text_weight.sum().clamp_min(1)
    loss = ((image_energy + text_energy) / 2 + eps).sqrt()
    token_error = (image_error + eps).sqrt()
    return loss, token_error
