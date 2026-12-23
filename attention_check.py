"""Run with python attention_check.py (PyTorch 2.8.0, CPU).

Mean attention on the latest 5 of 50 hourly events across 10,000
synthetic histories for decay coefficients 0, 0.5 and 1, respectively:
9.93%, 24.30%, 47.18%. Zero decay reproduced all 500,000 weights exactly.
This measures sensitivity to recency only. No user labels or ranking scores.
"""
import torch


def attention(scores, age_hours, decay):
    return (scores - decay * torch.log1p(age_hours)).softmax(-1)


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    scores = torch.randn(10000, 50)
    age = torch.arange(49, -1, -1).float()
    assert torch.equal(scores.softmax(-1), attention(scores, age, 0.0))
    for decay in [0.0, 0.5, 1.0]:
        weights = attention(scores, age, decay)
        recent = weights[:, -5:].sum(-1).mean().item()
        print(f'decay={decay}, recent share={recent:.2%}')
