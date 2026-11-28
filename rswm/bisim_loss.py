"""Bisimulation training signal for the visual_bench `bisim` / `bisim_norho` arms (exp/visual-bench-bisim).

Transcribed from the JEPA-Bisim reference code (https://github.com/jd-anderson/dino_bsmpc, commit b5ba1a0, read-only copy
under $RSWM_OUTPUT_DIR/external/dino_bsmpc; paper arXiv:2602.18639, Toso et al. 2026). Line numbers below refer to that copy.

  distance on latents   models/bisim.py:472-475   mean over the 196 patches first, then smooth-L1 summed over the feature dim -> (b, t)
  transition distance   models/bisim.py:265-281   mean over patches, squared L2 summed over features, mean over t, sqrt(+1e-8) -> (b,)
  target                models/bisim.py:505-508   gamma * transition distance (reward term off: conf/train.yaml:91 train_w_reward_loss False)
  gamma                 models/bisim.py:458, models/visual_world_model.py:243  default 0.99, never overridden (paper: not stated)
  squared error         models/bisim.py:511       (z_dist - target)^2, plus the two VC terms, mean over (b, t)
  var hinge             models/bisim.py:336-361, 421-437, 494   on cat(z, next_z) over the batch: relu(VC_target - sqrt(var + 1e-4)) mean over (p, d) -> (t,)
  cov regulariser       models/bisim.py:283-334, 499   per-patch (d x d) covariance of cat(z, next_z): (diag - VC_target)^2 mean + off-diagonal Frobenius / (d (d-1)) mean
  PCA variant           models/bisim.py:493-496   only when epoch > PCAloss_epoch; conf/train.yaml:68 PCAloss_epoch 2000 > epochs 100 (:34) -> never active
  VC_target 0.5, var_loss_coef 1, bisim_coef (lambda) 1   conf/train.yaml:63-66
  pairing               models/visual_world_model.py:263-327   replay memory of 1000 detached states (conf:69), comparison size 200 (conf:70):
                        the batch plus 200 - b sampled memory entries are shuffled with one random permutation, every row is paired with
                        the row at its permuted index, the loss is kept for the first b rows only (:305); before the memory holds
                        200 - b entries the batch alone is permuted (:308); memory updated after every training step (:326)
  actions               enter only through the (disabled) reward head; the partner keeps its own action (independent actions)
  detach                none in the loss: gradients flow through both sides of both distances (memory entries are detached copies)
  next state            the reference code compares the *observed* next-frame embeddings (visual_world_model.py:518-519, z_tgt);
                        the paper writes T_phi(w, a). Here, as specified for this arm, the next state is the one-step output of the
                        current (LoRA-adapted) predictor on (z, a); no detach (as in the code).
"""
import torch
import torch.nn.functional as F


class BisimMemory:
    """Circular replay memory of detached (z_src, p_src, a_src) windows (visual_world_model.py:192-241)."""
    def __init__(self, size, comparison, shapes, device='cuda'):
        self.size, self.comparison = int(size), int(comparison)
        self.z = torch.zeros(self.size, *shapes['z'], device=device)
        self.p = torch.zeros(self.size, *shapes['p'], device=device)
        self.a = torch.zeros(self.size, *shapes['a'], device=device)
        self.ptr, self.full = 0, False

    def available(self):
        return self.size if self.full else self.ptr

    def update(self, z, p, a):
        for i in range(len(z)):
            self.z[self.ptr] = z[i].detach(); self.p[self.ptr] = p[i].detach(); self.a[self.ptr] = a[i].detach()
            self.ptr = (self.ptr + 1) % self.size
            if self.ptr == 0:
                self.full = True

    def sample(self, n):
        idx = torch.randperm(self.available(), device=self.z.device)[:n]
        return self.z[idx], self.p[idx], self.a[idx]


def pooled_distance(z1, z2):
    """models/bisim.py:472-475: (b, t, p, d) -> (b, t)."""
    return F.smooth_l1_loss(z1.mean(2), z2.mean(2), reduction='none').sum(-1)


def transition_distance(n1, n2):
    """models/bisim.py:265-281: (b, t, p, d) -> (b,)."""
    diff = n1.mean(2) - n2.mean(2)
    return torch.sqrt(diff.pow(2).sum(-1).mean(-1) + 1e-8)


def var_hinge(z, target, eps):
    """models/bisim.py:336-361: variance over the batch per (t, p, d); relu(target - std) mean over (p, d) -> (t,)."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.relu(target - std).mean(dim=(1, 2))


def cov_reg(z, target, eps):
    """models/bisim.py:283-334: per-patch covariance of (N, p, d) samples; (diag - target)^2 mean + off-diagonal mean."""
    b, t, p, d = z.shape
    zf = z.reshape(-1, p, d)
    n = zf.shape[0]
    zc = zf - zf.mean(0, keepdim=True)
    c = torch.bmm(zc.permute(1, 2, 0), zc.permute(1, 0, 2)) / max(n - 1, 1)
    c = c + eps * torch.eye(d, device=c.device, dtype=c.dtype).unsqueeze(0)
    diag = torch.diagonal(c, dim1=1, dim2=2)
    diag_loss = (diag - target).pow(2).mean()
    offdiag = ((c * c).sum(dim=(1, 2)) - (diag * diag).sum(1)) / max(d * (d - 1), 1)
    return offdiag.mean() + diag_loss


def bisim_terms(z_src, z_tgt, t_src, p_src, a_src, predictor, memory, cfg):
    """One training step's bisimulation terms.

    z_src: adapted features of frames 0..t-2 (b, t-1, 196, 384), with grad;  z_tgt: frames 1..t-1 (b, t-1, 196, 384), with grad
    t_src: predictor one-step output on (z_src, p, a), feature channels only (b, t-1, 196, 384), with grad
    p_src, a_src: proprio / action inputs of the source frames (for the predictor on memory partners)
    predictor(z, p, a) -> one-step output feature channels (used under no_grad for memory partners)
    Returns a dict of scalar tensors: bisim (squared term mean), z_dist, transition, var, cov, total (= lambda * (bisim + var + cov)),
    and ints pairs_from_memory, memory_available.
    """
    b = z_src.shape[0]
    need = memory.comparison - b
    if memory.available() >= need and need > 0:
        zm, pm, am = memory.sample(need)
        with torch.no_grad():  # chunked: the upstream ViT materialises the (heads x 588 x 588) attention per sample
            tm = torch.cat([predictor(zm[k:k+cfg.get('chunk', 16)], pm[k:k+cfg.get('chunk', 16)], am[k:k+cfg.get('chunk', 16)]) for k in range(0, need, cfg.get('chunk', 16))])
        z_all = torch.cat([z_src, zm], 0); t_all = torch.cat([t_src, tm], 0); mode = need
    else:
        z_all, t_all, mode = z_src, t_src, 0
    perm = torch.randperm(z_all.shape[0], device=z_all.device)
    z2, t2 = z_all[perm], t_all[perm]
    z_dist = pooled_distance(z_all, z2)[:b]                                   # (b, t-1)
    trans = transition_distance(t_all, t2)[:b].unsqueeze(1).expand_as(z_dist)   # (b, t-1)
    target = cfg['gamma'] * trans
    sq = (z_dist - target).pow(2)
    both = torch.cat([z_src, z_tgt], 0)
    var = var_hinge(both, cfg['vc_target'], cfg['var_eps']) * cfg['var_coef']      # (t-1,)
    cov = cov_reg(both, cfg['vc_target'], cfg['cov_eps']) * cfg['var_coef']        # scalar
    per = sq + var.unsqueeze(0) + cov
    out = {'bisim': sq.mean(), 'z_dist': z_dist.mean(), 'transition': trans.mean(), 'var': var.mean(), 'cov': cov,
           'total': cfg['lambda'] * per.mean(), 'pairs_from_memory': mode, 'memory_available': memory.available()}
    memory.update(z_src, p_src, a_src)
    return out
