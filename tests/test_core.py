"""Unit tests for the dependency-light core (no model or GPU required)."""
import torch

from actdiff.diagnose import Trace
from actdiff.train import AnchorHook, mu_shift_loss, response_positions_from_labels


def test_mu_shift_loss():
    h = torch.randn(4, 3, 8)
    assert float(mu_shift_loss(h, h)) == 0.0
    assert abs(float(mu_shift_loss(h, h + 1.0)) - 1.0) < 1e-5


def test_response_positions_from_labels():
    labels = torch.tensor([[-100, -100, 5, 6, 7, -100], [-100, 9, -100, -100, -100, -100]])
    pos = response_positions_from_labels(labels, 3)
    assert pos.tolist() == [[2, 3, 4], [1, 1, 1]]  # first 3 supervised tokens; short row padded


def test_anchor_hook_captures_n_positions():
    hook = AnchorHook(3)
    hook(None, None, (torch.randn(2, 5, 8),))
    assert tuple(hook.captured.shape) == (2, 3, 8)


def test_trace_persistence_and_io(tmp_path):
    dirs = {"real": {0: torch.ones(2, 4)}, "blank": {0: torch.ones(2, 4)}}
    tr = Trace(directions=dirs, layers=[0], n_positions=2, conditions=["real", "blank"])
    assert abs(tr.persistence(against=["blank"])[0] - 1.0) < 1e-5  # identical traces -> cosine 1
    path = tmp_path / "trace.pt"
    tr.save(path)
    assert Trace.load(path).layers == [0]
