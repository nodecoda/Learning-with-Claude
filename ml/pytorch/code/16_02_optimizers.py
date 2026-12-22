from __future__ import annotations

import torch


def sgd_reference(weight: torch.Tensor, grad: torch.Tensor, lr: float, momentum: float, wd: float, nesterov: bool, buf: torch.Tensor):
    g = grad + wd * weight
    buf = buf.mul(momentum).add(g)
    if nesterov:
        g = g + momentum * buf
    else:
        g = buf
    return weight - lr * g, buf


def main() -> None:
    # 1) SGD momentum / nesterov / weight_decay：手算 vs 优化器
    grad = torch.tensor([0.5, -1.0])
    for momentum, nesterov in [(0.0, False), (0.9, False), (0.9, True)]:
        p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        opt = torch.optim.SGD([p], lr=0.1, momentum=momentum, weight_decay=0.01, nesterov=nesterov)
        w = p.detach().clone()
        buf = torch.zeros_like(w)
        matches = []
        for _ in range(3):
            p.grad = grad.clone()
            opt.step()
            w, buf = sgd_reference(w, grad, 0.1, momentum, 0.01, nesterov, buf)
            matches.append(torch.allclose(p, w, atol=1e-6))
        print(f"SGD momentum={momentum} nesterov={nesterov}: p={[round(x, 5) for x in p.tolist()]} allclose={all(matches)}")

    # 2) AdamW：decoupled weight decay 手算 3 步
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt = torch.optim.AdamW([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    w = p.detach().clone()
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    g = torch.tensor([0.2, -0.5])
    for t in range(1, 4):
        p.grad = g.clone()
        opt.step()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        w = w * (1 - 0.1 * 0.01) - 0.1 * m_hat / (torch.sqrt(v_hat) + 1e-8)
        print(f"AdamW step {t}: opt={[round(x, 7) for x in p.tolist()]} manual={[round(x, 7) for x in w.tolist()]} close={torch.allclose(p, w, atol=1e-6)}")

    print("AdamW state keys:", sorted(opt.state[p].keys()))
    print("AdamW state step:", opt.state[p]["step"].item(), "exp_avg:", [round(x, 6) for x in opt.state[p]["exp_avg"].tolist()])

    # 3) Adam(coupled weight_decay) vs AdamW vs Adam(decoupled_weight_decay=True)
    # 梯度为 0 的第一步能直接看出差异：coupled 把 wd*w 混进梯度，decoupled 只做权重衰减
    def one_step(cls, **kw):
        param = torch.nn.Parameter(torch.tensor([1.0]))
        o = cls([param], lr=0.1, weight_decay=0.1, **kw)
        param.grad = torch.tensor([0.0])
        o.step()
        return round(param.item(), 6), o.state[param]

    w_adamw, st_adamw = one_step(torch.optim.AdamW)
    w_adam_dec, st_adam_dec = one_step(torch.optim.Adam, decoupled_weight_decay=True)
    w_adam_cpl, st_adam_cpl = one_step(torch.optim.Adam)
    print("zero-grad step1 AdamW:", w_adamw, "Adam(decoupled=True):", w_adam_dec, "Adam(coupled):", w_adam_cpl)
    print("AdamW != Adam(coupled):", abs(w_adamw - w_adam_cpl) > 1e-4, "AdamW == Adam(decoupled):", abs(w_adamw - w_adam_dec) < 1e-7)
    print("coupled exp_avg after zero grad:", [round(x, 6) for x in st_adam_cpl["exp_avg"].tolist()])
    print("decoupled exp_avg after zero grad:", [round(x, 6) for x in st_adamw["exp_avg"].tolist()])

    # 4) RMSprop 第一步
    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.RMSprop([p], lr=0.01, alpha=0.99, eps=1e-8)
    p.grad = torch.tensor([1.0])
    opt.step()
    print("RMSprop step1:", round(p.item(), 7), "square_avg:", [round(x, 6) for x in opt.state[p]["square_avg"].tolist()])

    # 5) param_groups、逐组 lr、zero_grad 语义、state_dict 与恢复
    p1 = torch.nn.Parameter(torch.ones(1))
    p2 = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([{"params": [p1], "lr": 0.1}, {"params": [p2], "lr": 0.01}], lr=0.5)
    print("group lrs:", [g["lr"] for g in opt.param_groups], "defaults lr:", opt.defaults["lr"])
    p1.grad = torch.ones(1)
    p2.grad = torch.ones(1)
    opt.step()
    print("after step1:", p1.item(), p2.item())
    for group in opt.param_groups:
        group["lr"] = 0.0
    print("grad before zero_grad():", p1.grad)
    opt.zero_grad()
    print("grad after zero_grad() default:", p1.grad)
    p1.grad = torch.ones(1)
    opt.zero_grad(set_to_none=False)
    print("grad after set_to_none=False:", p1.grad)

    sd = opt.state_dict()
    print("state_dict top keys:", list(sd.keys()), "param_groups:", len(sd["param_groups"]), "state entries:", list(sd["state"].keys()))
    new_p = torch.nn.Parameter(torch.zeros(1))
    new_opt = torch.optim.SGD([new_p], lr=0.9)
    new_opt.load_state_dict({"state": {}, "param_groups": [{"params": [0], "lr": 0.123}]})
    print("loaded lr replaces default:", new_opt.param_groups[0]["lr"])


if __name__ == "__main__":
    main()
