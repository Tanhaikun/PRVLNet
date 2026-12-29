"""PRVLNet for text-guided medical image segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import VisualEncoder, TextAdapter, DecoderBlock
from .JSRR import JSRR, stable_normalize


def _angle(dot):
    return torch.acos(dot.clamp(-0.999, 0.999))


def _orthonormalize(matrix):
    """Fix the QR sign ambiguity using the diagonal of R."""
    q, r = torch.linalg.qr(matrix, mode="reduced")
    sign = r.diagonal(dim1=-2, dim2=-1).sign().detach()
    return q * sign.masked_fill(sign == 0, 1).unsqueeze(-2)


def positive_parameter(value):
    if value <= 0:
        raise ValueError("positive_parameter expects value > 0")
    value = torch.tensor(float(value))
    return nn.Parameter(torch.log(torch.expm1(value)))


# Frame construction and alignment
def _build_frame(x, valid, rank, basis_ridge):
    work = x.float()
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    position = (valid.cumsum(-1) - 0.5) / count * rank - 0.5
    center = torch.arange(rank, device=x.device, dtype=position.dtype)[None, :, None]
    weight = (1 - (position[:, None, :] - center).abs()).clamp_min(0)
    weight = weight * valid[:, None, :]
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-3)
    prototype = stable_normalize(weight @ work, eps=1e-3)
    candidate = prototype.transpose(-2, -1)

    anchor = torch.eye(candidate.shape[1], rank, device=x.device, dtype=work.dtype).unsqueeze(0)
    scale = candidate.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    candidate = candidate + basis_ridge * scale / rank**0.5 * anchor
    return _orthonormalize(candidate).to(x.dtype)


def _shared_basis(image_frame, text_frame, polar_iters):
    cross = image_frame.float().transpose(-2, -1) @ text_frame.float()
    cross = torch.nan_to_num(cross, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
    polar = cross / cross.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-3)
    for _ in range(polar_iters):
        polar = 1.5 * polar - 0.5 * polar @ polar.transpose(-2, -1) @ polar
    rotation = _orthonormalize(polar).transpose(-2, -1)
    aligned_text = text_frame.float() @ rotation
    orientation = torch.sign((image_frame.float() * aligned_text).sum(1, keepdim=True)).detach()
    aligned_text = aligned_text * torch.where(orientation == 0, torch.ones_like(orientation), orientation)
    return _orthonormalize(image_frame.float() + aligned_text)


# Cross-modal routing
def _geometric_route(image, text, valid, temperature, eps):
    cosine = torch.einsum("bnr,blr->bnl", image, text).clamp(-0.999, 0.999)
    temperature = temperature.float().clamp_min(1e-3)
    log_kernel = cosine.float() / temperature
    log_kernel = log_kernel.masked_fill(~valid[:, None, :], float("-inf"))
    log_image_degree = torch.logsumexp(log_kernel, dim=-1, keepdim=True)
    text_degree_input = torch.where(valid[:, None, :], log_kernel, torch.zeros_like(log_kernel))
    log_text_degree = torch.logsumexp(text_degree_input, dim=-2, keepdim=True)
    log_symmetric = log_kernel - 0.5 * (log_image_degree + log_text_degree)
    log_symmetric = log_symmetric.masked_fill(~valid[:, None, :], float("-inf"))
    row_peak = log_symmetric.amax(-1, keepdim=True)
    symmetric = torch.exp(log_symmetric - row_peak)
    symmetric = symmetric * valid[:, None, :].to(symmetric.dtype)
    route = symmetric / symmetric.sum(-1, keepdim=True).clamp_min(eps)
    return route


def _slerp(x, y, amount, eps):
    x = stable_normalize(x, eps=1e-3)
    y = stable_normalize(y, eps=1e-3)
    dot = (x * y).sum(-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    angle = _angle(dot)
    sine = torch.sin(angle).clamp_min(0.03)
    curved = torch.sin((1 - amount) * angle) / sine * x + torch.sin(amount * angle) / sine * y
    linear = stable_normalize((1 - amount) * x + amount * y, eps=1e-3)
    return torch.where(angle < 1e-3, linear, stable_normalize(curved, eps=1e-3))


def _route_confidence(route, valid, eps):
    entropy = -(route * route.clamp_min(1e-6).log()).sum(-1)
    length = valid.sum(-1, keepdim=True)
    maximum = length.float().log().clamp_min(eps)
    return torch.where(length > 1, 1 - entropy / maximum, torch.ones_like(entropy)).clamp(0, 1)


def _refine_routing(image, interlingua, text, valid, temperature, eps):
    temperature = temperature.float().clamp_min(eps)
    cost_ib = _angle(torch.einsum("bnr,bkr->bnk", image.float(), interlingua.float())).square()
    cost_bt = _angle(torch.einsum("bkr,blr->bkl", interlingua.float(), text.float())).square()
    cost_ib = cost_ib - cost_ib.amin(-1, keepdim=True)
    valid_cost = cost_bt.masked_fill(~valid[:, None, :], float("inf"))
    cost_bt = cost_bt - valid_cost.amin(-1, keepdim=True)
    kernel_ib = torch.exp(-cost_ib / temperature)
    kernel_bt = torch.exp(-cost_bt / temperature) * valid[:, None, :].to(cost_bt.dtype)
    bridge_degree = (kernel_ib.sum(1) + kernel_bt.sum(-1)).clamp_min(eps)
    effective = kernel_ib @ (kernel_bt / bridge_degree.unsqueeze(-1))
    image_degree = effective.sum(-1, keepdim=True).clamp_min(eps)
    text_degree = effective.sum(-2, keepdim=True).clamp_min(eps)
    effective = effective / torch.sqrt(image_degree * text_degree)
    route = effective / effective.sum(-1, keepdim=True).clamp_min(eps)
    matched_raw = route @ text.float()
    rho = matched_raw.norm(dim=-1).clamp(0, 1)
    matched_text = stable_normalize(matched_raw, eps=1e-3)
    agreement = (rho * _route_confidence(route, valid, eps)).clamp(0, 1)
    refined_bridge = _slerp(image, matched_text, 0.5 * agreement.unsqueeze(-1), eps)
    return refined_bridge, agreement


# Tangent-space operations
def _log_map(base, target):
    cosine = (base * target).sum(-1, keepdim=True).clamp(-0.999, 0.999)
    angle = _angle(cosine)
    tangent = target - cosine * base
    return tangent * angle / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-3)


def _exp_map(base, tangent, eps):
    output_dtype = base.dtype
    base_work = stable_normalize(base.float(), eps=1e-3)
    tangent_work = tangent.float()
    tangent_work = tangent_work - (tangent_work * base_work).sum(-1, keepdim=True) * base_work
    norm = tangent_work.norm(dim=-1, keepdim=True).clamp_min(eps)
    direction = tangent_work / norm
    point = torch.cos(norm) * base_work + torch.sin(norm) * direction
    return stable_normalize(point, eps=1e-3).to(output_dtype)


class OFRM(nn.Module):
    def __init__(self, dim=512, rank=32, temperature=0.15, basis_ridge=1e-3, polar_iters=6, eps=1e-6):
        super().__init__()
        if rank < 1 or rank > dim:
            raise ValueError("rank must be in [1, dim]")
        if basis_ridge <= 0 or polar_iters < 1:
            raise ValueError("basis_ridge and polar_iters must be positive")
        self.rank = rank

        self.basis_ridge = min(float(basis_ridge), 1e-2)
        self.polar_iters = int(polar_iters)
        self.eps = eps

        self.image_geometry = nn.Identity()

        if not 0.04 <= temperature <= 0.50:
            raise ValueError("temperature must be in [0.04, 0.50]")
        ratio = torch.tensor((temperature - 0.04) / (0.50 - 0.04)).clamp(1e-4, 1 - 1e-4)
        self.raw_temperature = nn.Parameter(torch.logit(ratio))

    def forward(self, image, text, mask=None):
        valid = torch.ones(text.shape[:2], device=text.device, dtype=torch.bool) if mask is None else mask.bool()
        if (~valid.any(1)).any():
            raise ValueError("each sample must contain at least one valid text token")
        image_valid = torch.ones(image.shape[:2], device=image.device, dtype=torch.bool)
        temperature = 0.04 + 0.46 * torch.sigmoid(self.raw_temperature)

        image_geometry = self.image_geometry(image)
        image_direction = stable_normalize(image_geometry, eps=1e-3)
        text_direction = stable_normalize(text, eps=1e-3)
        text_direction = text_direction * valid.unsqueeze(-1).to(text_direction.dtype)

        # The shortest valid sequence bounds the shared rank for the batch.
        rank = max(1, min(self.rank, image.shape[1], text.shape[1], int(valid.sum(1).min().item())))
        image_frame = _build_frame(image_direction, image_valid, rank, self.basis_ridge)
        text_frame = _build_frame(text_direction, valid, rank, self.basis_ridge)
        shared_basis = _shared_basis(image_frame, text_frame, self.polar_iters)

        image_coordinate = image_direction.float() @ shared_basis
        image_projected = stable_normalize(image_coordinate, eps=1e-3)
        text_projected = stable_normalize(text_direction.float() @ shared_basis, eps=1e-3)
        text_projected = text_projected * valid.unsqueeze(-1).to(text_projected.dtype)
        route = _geometric_route(image_projected, text_projected, valid, temperature, self.eps)
        matched_raw = route @ text_projected
        rho = matched_raw.float().norm(dim=-1).clamp(0.0, 1.0)
        matched_text = stable_normalize(matched_raw, eps=1e-3)
        entropy_confidence = _route_confidence(route, valid, self.eps)
        routing_agreement = (rho * entropy_confidence).clamp(0.0, 1.0)
        alpha = 0.5 * routing_agreement.unsqueeze(-1)
        interlingua = _slerp(image_projected, matched_text, alpha, self.eps)

        interlingua, routing_agreement = _refine_routing(
            image_projected, interlingua, text_projected, valid, temperature, self.eps)

        jsrr_loss, visual_residual = JSRR(image_direction, text_direction, shared_basis, valid, self.eps)
        reconstruction_confidence = torch.exp(-visual_residual)
        agreement = routing_agreement * reconstruction_confidence
        agreement = agreement.clamp(0, 1).unsqueeze(-1)

        replacement = _slerp(image_projected, interlingua, reconstruction_confidence.unsqueeze(-1), self.eps)
        coordinate_scale = image_coordinate.norm(dim=-1, keepdim=True).detach()
        image_parallel = torch.einsum("bnr,bdr->bnd", image_coordinate, shared_basis)
        image_orthogonal = image_direction.float() - image_parallel
        replacement_parallel = torch.einsum("bnr,bdr->bnd", replacement * coordinate_scale, shared_basis)
        state_direction = stable_normalize(image_orthogonal + replacement_parallel, eps=1e-3)
        image_scale = image.float().norm(dim=-1, keepdim=True).detach().clamp_min(1e-3)
        state = (state_direction * image_scale).to(image.dtype)
        return (
            state,
            shared_basis.to(image.dtype),
            interlingua.to(image.dtype),
            agreement.to(image.dtype),
            jsrr_loss,
        )


class PCGSolver(nn.Module):
    def __init__(self, grid=7, iters=5, eps=1e-6):
        super().__init__()
        self.grid = int(grid)
        self.iters = int(iters)
        self.eps = float(eps)
        row = torch.arange(grid).repeat_interleave(grid)
        col = torch.arange(grid).repeat(grid)
        offsets = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]])
        neighbor = torch.stack([row, col], -1)[:, None] + offsets
        valid = (neighbor >= 0).all(-1) & (neighbor < grid).all(-1)
        neighbor = neighbor[..., 0] * grid + neighbor[..., 1]
        self.register_buffer("neighbor", neighbor.masked_fill(~valid, -1))
        self.register_buffer("valid_neighbor", valid)
        self.register_buffer("spatial_weight", offsets.float().square().sum(-1).rsqrt())
        self.raw_smoothness = positive_parameter(0.50)
        self.raw_damping = positive_parameter(0.10)

    def forward(self, tangent_target, visual, deficiency):
        if tangent_target.shape[1] != self.grid * self.grid:
            raise ValueError("graph token count does not match grid")

        output_dtype = tangent_target.dtype
        tangent_target_work = torch.nan_to_num(tangent_target.float(), nan=0.0, posinf=0.0, neginf=0.0)
        visual_work = torch.nan_to_num(visual.float(), nan=0.0, posinf=0.0, neginf=0.0)
        data_weight = torch.nan_to_num(deficiency.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if data_weight.ndim == 2:
            data_weight = data_weight.unsqueeze(-1)

        index = self.neighbor.clamp_min(0)
        unit = stable_normalize(visual_work, eps=1e-3)
        cosine = (unit.unsqueeze(2) * unit[:, index]).sum(-1).clamp(-1, 1)
        boundary = (visual_work.unsqueeze(2) - visual_work[:, index]).square().mean(-1).add(1e-6).sqrt()

        raw_affinity = (0.5 + 0.5 * cosine) * torch.exp(-boundary) * self.spatial_weight
        raw_affinity = raw_affinity * self.valid_neighbor.unsqueeze(0).to(raw_affinity.dtype)

        batch, tokens = tangent_target_work.shape[:2]
        dense_affinity = tangent_target_work.new_zeros(batch, tokens, tokens)
        dense_index = index.unsqueeze(0).expand(batch, -1, -1)
        dense_affinity.scatter_add_(2, dense_index, raw_affinity)
        dense_affinity = 0.5 * (dense_affinity + dense_affinity.transpose(-2, -1))
        raw_degree = dense_affinity.sum(-1, keepdim=True).clamp_min(self.eps)
        normalization = torch.sqrt(raw_degree * raw_degree.transpose(-2, -1)).clamp_min(self.eps)
        affinity = dense_affinity / normalization
        affinity = 0.5 * (affinity + affinity.transpose(-2, -1))

        smoothness = F.softplus(self.raw_smoothness).clamp_max(4.0)
        damping = F.softplus(self.raw_damping).clamp(1e-3, 2.0)
        degree = affinity.sum(-1, keepdim=True)

        diagonal = (data_weight + damping + smoothness * degree).clamp_min(self.eps)
        right_hand_side = data_weight * tangent_target_work

        def apply_operator(value):
            propagated = torch.bmm(affinity, value)
            return diagonal * value - smoothness * propagated

        completed_tangent = torch.zeros_like(tangent_target_work)
        pcg_residual = right_hand_side - apply_operator(completed_tangent)
        preconditioned = pcg_residual / diagonal
        direction = preconditioned.clone()
        residual_inner = (pcg_residual * preconditioned).sum(1, keepdim=True)
        residual_inner = torch.nan_to_num(residual_inner, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

        for _ in range(self.iters):
            operator_direction = apply_operator(direction)
            denominator = (direction * operator_direction).sum(1, keepdim=True)
            denominator = torch.nan_to_num(denominator, nan=0.0, posinf=0.0, neginf=0.0)
            active = (
                (residual_inner > self.eps)
                & (denominator > self.eps)
                & torch.isfinite(residual_inner)
                & torch.isfinite(denominator)
            )
            safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
            step = torch.where(active, residual_inner / safe_denominator, torch.zeros_like(residual_inner))
            completed_tangent = completed_tangent + step * direction
            pcg_residual = pcg_residual - step * operator_direction
            next_preconditioned = pcg_residual / diagonal
            next_inner = (pcg_residual * next_preconditioned).sum(1, keepdim=True)
            next_inner = torch.nan_to_num(next_inner, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            safe_inner = torch.where(active, residual_inner.clamp_min(self.eps), torch.ones_like(residual_inner))
            coefficient = torch.where(active, next_inner / safe_inner, torch.zeros_like(next_inner))
            direction = next_preconditioned + coefficient * direction
            residual_inner = next_inner

        return completed_tangent.to(output_dtype)


class PTCM(nn.Module):
    def __init__(self, channels, dim, grid=7, solver_iters=5, eps=1e-6):
        super().__init__()
        self.grid, self.eps = int(grid), float(eps)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.to_common = nn.Conv2d(channels, dim, 1, bias=False)
        self.to_feature = nn.Linear(dim, channels, bias=False)
        nn.init.orthogonal_(self.to_common.weight.flatten(1))
        with torch.no_grad():
            self.to_feature.weight.copy_(self.to_common.weight.flatten(1).transpose(0, 1))
        num_groups = next(g for g in range(8, 0, -1) if channels % g == 0)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        nn.init.dirac_(self.refine[-1].weight)
        with torch.no_grad():
            self.refine[-1].weight.mul_(1e-2)
        self.solver = PCGSolver(grid, solver_iters, eps)

    def forward(self, feature, shared_basis, interlingua, previous_quality):
        batch, channels, height, width = feature.shape
        visual = self.to_common(self.pool(feature)).flatten(2).transpose(1, 2)
        projected = stable_normalize(torch.einsum("bnd,bdr->bnr", visual.float(), shared_basis.float()), eps=1e-3)
        distance = _angle((projected * interlingua.float()).sum(-1))
        distance_square = distance.square()
        bandwidth = distance_square.detach().mean(1, keepdim=True).clamp(0.05, 4.0)
        observed_quality = torch.exp(-distance_square / bandwidth).unsqueeze(-1)
        inherited_quality = previous_quality.float().clamp(0, 1)
        deficiency = (inherited_quality * (1.0 - observed_quality)).clamp(0, 1)
        tangent_target = _log_map(projected, interlingua.float())
        completed_tangent = self.solver(tangent_target, projected, deficiency)
        completed_point = _exp_map(projected, completed_tangent, self.eps)
        geometry_correction = completed_point.float() - projected.float()
        correction = torch.einsum("bnr,bdr->bnd", geometry_correction, shared_basis.float())
        correction = self.to_feature(correction.to(feature.dtype))
        correction = correction.transpose(1, 2).reshape(batch, channels, self.grid, self.grid)
        correction = self.refine(correction)
        correction = F.interpolate(correction, (height, width), mode="bilinear", align_corners=False)
        feature = feature + correction
        actual_visual = self.to_common(self.pool(feature)).flatten(2).transpose(1, 2)
        actual_projected = stable_normalize(
            torch.einsum("bnd,bdr->bnr", actual_visual.float(), shared_basis.float()), eps=1e-3
        )
        actual_distance = _angle((actual_projected * interlingua.float()).sum(-1))
        actual_quality = torch.exp(-actual_distance.square() / bandwidth).unsqueeze(-1)
        return feature, actual_quality.to(feature.dtype)


class PRVLNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, base_c=64, text_dim=768, dim=512, grid=7,
                 plane_rank=32, geometry_temperature=0.15, basis_ridge=1e-3,
                 frame_polar_iters=6, graph_iters=5, **_):
        super().__init__()
        self.grid = int(grid)
        self.encoder = VisualEncoder(n_channels, base_c)
        channels = self.encoder.channels

        self.text = TextAdapter(text_dim, dim)
        self.to_token = nn.Conv2d(channels[-1], dim, 1, bias=False)
        nn.init.orthogonal_(self.to_token.weight.flatten(1))
        self.position = nn.Parameter(torch.zeros(1, grid * grid, dim))
        # Keep the original module paths for strict checkpoint loading.
        self.mediator = OFRM(
            dim=dim,
            rank=plane_rank,
            temperature=geometry_temperature,
            basis_ridge=basis_ridge,
            polar_iters=frame_polar_iters,
        )
        self.from_state = nn.Conv2d(dim, channels[-1], 1, bias=False)
        nn.init.orthogonal_(self.from_state.weight.flatten(1), gain=1e-3)

        decoder_channels = [base_c * 4, base_c * 2, base_c, base_c]
        skip_channels = list(reversed(channels[:-1]))
        decoder_inputs = [channels[-1]] + decoder_channels[:-1]
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(skip_c, decoder_c, out_c)
                for skip_c, decoder_c, out_c in zip(skip_channels, decoder_inputs, decoder_channels)
            ]
        )
        self.completion = nn.ModuleList([PTCM(out_c, dim, grid, graph_iters) for out_c in decoder_channels])
        self.head = nn.Conv2d(decoder_channels[-1], n_classes, 1)

    def forward(self, image, text, text_mask=None):
        """Map BCHW images, BLD text embeddings and a BL validity mask to logits and JSRR."""
        output_size = image.shape[-2:]
        features = self.encoder(image)
        text_tokens = self.text(text, text_mask)

        deep = features[-1]
        image_tokens = (
            self.to_token(F.adaptive_avg_pool2d(deep, (self.grid, self.grid))).flatten(2).transpose(1, 2)
        )
        image_tokens = image_tokens + self.position

        state, shared_basis, interlingua, agreement, jsrr_loss = self.mediator(
            image_tokens, text_tokens, text_mask
        )
        state_delta = (state - image_tokens).transpose(1, 2).reshape(image.shape[0], -1, self.grid, self.grid)
        state_delta = self.from_state(state_delta)
        state_delta = F.interpolate(state_delta, deep.shape[-2:], mode="bilinear", align_corners=False)
        deep = deep + state_delta

        decoder = deep
        for skip, decode, correct in zip(reversed(features[:-1]), self.decoder, self.completion):
            decoder = decode(skip, decoder)
            decoder, agreement = correct(decoder, shared_basis, interlingua, agreement)

        logits = self.head(decoder)
        if logits.shape[-2:] != output_size:
            logits = F.interpolate(logits, output_size, mode="bilinear", align_corners=False)
        return logits, jsrr_loss
