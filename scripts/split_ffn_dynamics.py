"""Trace early FFN movement at fixed block inputs on the original training path."""

import hashlib
import math


def batches(train, cfg, order, n, pairs=()):
    import torch

    gen = torch.Generator().manual_seed(63000 + cfg["seed"])
    starts = torch.randint(len(train) - 64, (cfg["steps"], cfg["batch"]), generator=gen)
    if n > len(starts) or hashlib.sha256(starts.numpy().tobytes()).hexdigest() != order:
        raise ValueError("training order differs")
    for i in pairs:
        pair = starts[i - 1 : i + 1, :, None] + torch.arange(65)
        if torch.isin(pair[0], pair[1]).any():
            raise ValueError("successive probes share training examples")
    for indices in starts[:n]:
        z = train[indices[:, None] + torch.arange(65)].long()
        yield z[:, :64].contiguous(), z[:, 1:].contiguous()


def diagonal(p, no, ni):
    """Column energies in the normalized center convention at general angles."""
    import torch

    a2 = p[:, 0].square()

    def c(n, j):
        return a2 * (1 - 0.75 * n * n / (n * n - 1) * (2 * p[:, j]).sin())

    return torch.stack((torch.ones_like(a2), c(no, 2), a2, c(ni, 4), a2), 1)


def proposal(opt, params, cfg, step):
    """Independently reconstruct the two denominator choices before a CSTAdam step."""
    import torch

    if cfg["arm"] == "dense":
        return {}
    group = opt.param_groups[1]
    b1, b2 = group["betas"]
    eta = group["lr"]
    d = cfg["width"]

    def per_param(p, name):
        g = p.grad
        h = opt.state.get(p, {})
        if int(h.get("step", 0)) != step - 1:
            raise ValueError("unexpected moment index")
        m, v = h.get("exp_avg", 0), h.get("exp_avg_sq", 0)
        m = (b1 * m + (1 - b1) * g) / (1 - b1**step)
        v_now = ((b2 * v + (1 - b2) * g.square()) / (1 - b2**step)).sqrt()
        v_old = (v / (1 - b2 ** (step - 1))).sqrt() if step > 1 else v_now
        dims = (4 * d, d) if ".up." in name else (d, 4 * d)
        diag = diagonal(p, *dims)
        cost = eta * cfg["penalty"] * diag
        h0 = cost + group["eps"]
        return torch.stack(
            (
                -eta * m / (v_old + h0),
                -eta * m / (v_now + h0),
                diag,
                cost / (v_old + h0),
            ),
            2,
        )

    return {name: per_param(p, name) for name, p in params.items()}


def weight(model, params, d):
    """Recover the effective linear maps from the same forward used for training."""
    import torch

    first = next(iter(params.values()))
    eye = {n: torch.eye(n, device=first.device, dtype=first.dtype) for n in (d, 4 * d)}
    out = {}
    for name, p in params.items():
        if name.endswith(".weight"):
            out[name] = p.detach().clone()
        else:
            module = model.get_submodule(name.removesuffix(".atom_state.atoms.p"))
            if module.atoms.p is not p:
                raise ValueError("unknown FFN table")
            ni = d if ".up." in name else 4 * d
            out[name] = module(eye[ni]).T.contiguous()
    return out


def statistics(before, after, proposals, weights, next_weights):
    """Compare global Frobenius movement, the diagonal cost and the two proposals."""
    import torch

    def norm2(v):
        return sum(x.square().sum() for x in v)

    w2 = norm2(weights.values())
    delta2 = norm2(next_weights[k] - w for k, w in weights.items())
    out = {"relative_W": float((delta2 / w2).sqrt())}
    if proposals:
        v = torch.cat(list(proposals.values()), dim=0)
        old, now, diag, ratio = v.unbind(2)
        shifts = torch.cat([p - before[k] for k, p in after.items()], dim=0)
        err = norm2((p - (before[k] + proposals[k][:, :, 0]) for k, p in after.items()))
        approx2 = (diag * shifts.square()).sum()
        out.update(
            diag_ratio=float((delta2 / approx2).sqrt()),
            relative_diag=float((approx2 / w2).sqrt()),
            centroid_stay=float((shifts[:, [1, 3]] == 0).float().mean()),
            amplitude_rms=float(shifts[:, 0].square().mean().sqrt()),
            center_rms=float(shifts[:, [1, 3]].square().mean().sqrt()),
            p_old_now=float(
                ((diag * old.square()).sum() / (diag * now.square()).sum()).sqrt()
            ),
            penalty_mean=float(ratio.mean()),
            proposal_err=float((err / norm2([shifts])).sqrt()),
            largest=float(shifts.abs().max()),
        )
    return out


def counterfactual(model, batch, params, prev, estimates):
    """Test only the FFN denominator on a disjoint batch after the full update."""
    import torch
    from torch.nn import functional as F

    x, y = batch

    def evaluate():
        return float(F.cross_entropy(model(x).reshape(-1, 256), y.flatten()))

    actual = evaluate()
    out = {"next_ce": actual}
    if estimates:
        saved = {k: p.detach().clone() for k, p in params.items()}
        try:
            for j, key in enumerate(("reconstructed", "current")):
                for k, p in params.items():
                    p.copy_(prev[k] + estimates[k][:, :, j])
                out[key] = evaluate()
        finally:
            for k, p in params.items():
                p.copy_(saved[k])
        if not all(torch.equal(p, saved[k]) for k, p in params.items()):
            raise ValueError("failed to restore live trajectory")
    return out


def trace(core, cfg, device, train, order, points=(1, 2, 3, 4, 8, 16, 32, 64)):
    """Use live gradients for all weights. Re-evaluate the FFN on saved inputs."""
    import torch
    from torch.nn import functional as F

    from scripts.split_ffn_endpoint import state

    model, opt = state(core, cfg, None, device)
    params = {n: p for n, p in model.named_parameters() if ".up." in n or ".down." in n}
    if len(params) != 6:
        raise ValueError("FFN parameter count")
    result = []
    data = list(batches(train, cfg, order, max(points) + 1, points))
    for step, (x, y) in enumerate(data[:-1], 1):
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        ins, outs, hooks = [], [], []
        selected = step in points

        def capture(buf):
            def hook(_module, _input, activation):
                buf.append(activation.detach())

            return hook

        if selected:
            for b in model.blocks:
                hooks.extend(
                    (
                        b.ln2.register_forward_hook(capture(ins)),
                        b.down.register_forward_hook(capture(outs)),
                    )
                )
        try:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.flatten())
        finally:
            for h in hooks:
                h.remove()
        if (
            result
            and result[-1]["step"] == step - 1
            and abs(float(loss.detach()) - result[-1]["next_ce"]) > 2e-5
        ):
            raise ValueError("training loss after restoration drifted")
        loss.backward()
        if not selected:
            opt.step()
            continue
        with torch.no_grad():
            estimates = proposal(opt, params, cfg, step)
            W = weight(model, params, cfg["width"])
            prev = {k: p.detach().clone() for k, p in params.items()}
        opt.step()
        with torch.no_grad():
            W2 = weight(model, params, cfg["width"])
            stats = statistics(prev, params, estimates, W, W2)
            stats.update(
                counterfactual(
                    model,
                    tuple(t.to(device) for t in data[step]),
                    params,
                    prev,
                    estimates,
                )
            )
            next_out = [
                b.down(F.gelu(b.up(z))) for z, b in zip(ins, model.blocks, strict=True)
            ]

            def rms(zs):
                return float(torch.stack([z.square().mean().sqrt() for z in zs]).mean())

            stats.update(
                step=step,
                loss=float(loss),
                branch=rms(outs),
                after=rms(next_out),
                change=rms([a - b for a, b in zip(next_out, outs, strict=True)]),
            )
            if not all(map(math.isfinite, stats.values())):
                raise ValueError("nonfinite diagnostics")
            result.append(stats)
        del W, W2, estimates, prev
    if [r["step"] for r in result] != list(points):
        raise ValueError("missing step")
    return result
