"""Tests for networks, masking and parameter sharing (Report §3.4)."""

import numpy as np
import torch

from src.agents.networks import CARRIER, PICKER, IPPOPolicy, masked_logits
from src.agents.ppo import RoleBatch, ppo_update


def make_policy():
    torch.manual_seed(0)
    return IPPOPolicy(139, {CARRIER: 55, PICKER: 49}, n_carriers=2)


def test_role_sharing():
    p = make_policy()
    assert p.net(0) is p.net(1)
    assert p.net(2) is not p.net(0)
    assert p.net(0).actor.network[-1].out_features == 55
    assert p.net(2).actor.network[-1].out_features == 49
    assert p.net(0).critic.network[-1].out_features == 1
    # separate actor and critic parameters
    actor_ids = {id(q) for q in p.net(0).actor.parameters()}
    assert not actor_ids & {id(q) for q in p.net(0).critic.parameters()}


def _book_init_reference(seed: int):
    """The book's init written out by hand: every Linear orthogonal with gain sqrt(2), zero bias, built in
    the same order as IPPOPolicy (carrier then picker; per role actor then critic)."""
    torch.manual_seed(seed)
    ref = {}
    for role, n in ((CARRIER, 55), (PICKER, 49)):
        for part, out in (("actor", n), ("critic", 1)):
            dims = [139, 128, 128, out]
            for j in range(3):
                lin = torch.nn.Linear(dims[j], dims[j + 1])
                torch.nn.init.orthogonal_(lin.weight.data, gain=np.sqrt(2))
                torch.nn.init.constant_(lin.bias.data, 0)
                ref[f"nets.{role}.{part}.network.{2 * j}.weight"] = lin.weight.data
                ref[f"nets.{role}.{part}.network.{2 * j}.bias"] = lin.bias.data
    return ref


def test_default_init_is_the_book_init_bit_for_bit():
    """Adding actor_out_gain must not change the default initialisation."""
    for seed in (0, 99):
        torch.manual_seed(seed)
        sd = IPPOPolicy(139, {CARRIER: 55, PICKER: 49}, n_carriers=2).state_dict()
        ref = _book_init_reference(seed)
        assert sd.keys() == ref.keys()
        assert all(torch.equal(sd[k], ref[k]) for k in sd)


def test_actor_out_gain_rescales_only_the_actor_output_layers():
    torch.manual_seed(7)
    base = IPPOPolicy(139, {CARRIER: 55, PICKER: 49}, n_carriers=2).state_dict()
    torch.manual_seed(7)
    small = IPPOPolicy(139, {CARRIER: 55, PICKER: 49}, n_carriers=2, actor_out_gain=0.01).state_dict()
    changed = {f"nets.{role}.actor.network.4.weight" for role in (CARRIER, PICKER)}
    for k in base:
        if k in changed:
            assert torch.allclose(small[k], base[k] * (0.01 / np.sqrt(2)), atol=1e-8)
            assert small[k].abs().max() < 0.01 + 1e-6  # orthogonal rows/cols scaled by the gain
        else:
            assert torch.equal(small[k], base[k]), k  # critics, hidden layers and biases untouched


def test_masked_actions_never_sampled_even_with_huge_logits():
    p = make_policy()
    rng = np.random.default_rng(0)
    mask = np.zeros(55, bool)
    mask[[3, 17, 54]] = True
    with torch.no_grad():  # push every masked action's logit far above the valid ones
        bias = p.net(0).actor.network[-1].bias
        bias[:] = 50.0
        bias[[3, 17, 54]] = -50.0
    gen = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(10_000):
        obs = rng.random(139).astype(np.float32)
        a, logp, v = p.act(0, obs, mask, gen)
        assert mask[a] and np.isfinite(logp) and np.isfinite(v)
        seen.add(a)
    assert seen <= {3, 17, 54}
    a, _, _ = p.act(0, rng.random(139).astype(np.float32), mask, gen, greedy=True)
    assert mask[a]


def test_masked_probability_is_exactly_zero():
    logits = torch.tensor([[100.0, 0.0, -3.0]])
    mask = torch.tensor([[False, True, True]])
    probs = torch.softmax(masked_logits(logits, mask), -1)
    assert probs[0, 0].item() == 0.0
    assert torch.isclose(probs.sum(), torch.tensor(1.0))


def _batch(n, n_actions, gen):
    obs = torch.rand(n, 139, generator=gen)
    mask = torch.rand(n, n_actions, generator=gen) < 0.2
    mask[:, -1] = True
    action = torch.tensor([int(torch.nonzero(m)[0]) for m in mask])
    return obs, mask, action


def test_ppo_update_ratio_one_and_param_change():
    p = make_policy()
    net = p.nets[PICKER]
    gen = torch.Generator().manual_seed(1)
    obs, mask, action = _batch(64, 49, gen)
    with torch.no_grad():
        logp = net.dist_logits(obs, mask).gather(1, action[:, None]).squeeze(1)
    batch = RoleBatch(obs, mask, action, logp, adv=torch.randn(64, generator=gen),
                      ret=torch.randn(64, generator=gen))
    before = [q.clone() for q in net.parameters()]
    carrier_before = [q.clone() for q in p.nets[CARRIER].parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    m = ppo_update(net, opt, batch, epochs=4, minibatches=4, clip=0.2, entropy_coef=0.01, value_coef=0.5,
                   max_grad_norm=0.5, generator=gen)
    assert abs(m["ratio_first"] - 1.0) < 1e-5  # old log-probs = current policy before the first step
    assert all(np.isfinite(v) for v in m.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    # the picker update leaves the carrier network untouched
    assert all(torch.equal(a, b) for a, b in zip(carrier_before, p.nets[CARRIER].parameters()))
