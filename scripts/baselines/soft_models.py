"""
Pick the verified continuous relaxation for whichever QGNN is being explained.

  EQGC     -> soft_eqgc.SoftEQGC      mask multiplies an edge *phase*
  mp-qgnn  -> soft_mpqgnn.SoftMPQGNN  mask enters through a real-valued degree (j = 1)

Both are exact at binary masks and each has its own `verify_against_discrete`,
which the runner calls as a hard gate before any gradient explainer runs.
"""

from __future__ import annotations


def is_mpqgnn(model) -> bool:
    return type(model).__name__ == "MPQGNNClassifier"


def _untempered(model):
    """(inner model, T) for a model wrapped by run_baselines_cases._Tempered, else (model, 1)."""
    if type(model).__name__ == "_Tempered":
        return model.inner, model.T
    return model, 1.0


class _TemperedSoft:
    """The relaxation of the inner model, with its logit divided by T (as the wrapper does)."""
    def __init__(self, soft, T):
        self._soft, self.T = soft, T

    def __getattr__(self, name):
        return getattr(self._soft, name)

    def logit(self, mask):
        return self._soft.logit(mask) / self.T

    def prob_class1(self, mask):
        import torch
        return torch.sigmoid(self.logit(mask))


def make_soft(model, g, level: str = "edge"):
    model, T = _untempered(model)
    if T != 1.0:
        return _TemperedSoft(make_soft(model, g, level), T)
    if is_mpqgnn(model):
        from soft_mpqgnn import SoftMPQGNN
        return SoftMPQGNN(model, g, level)
    from soft_eqgc import SoftEQGC
    return SoftEQGC(model, g, level)


def verify(model, g) -> dict:
    model, _ = _untempered(model)      # exactness of the relaxation does not depend on T
    if is_mpqgnn(model):
        from soft_mpqgnn import verify_against_discrete
        return verify_against_discrete(model, g, "edge")
    from soft_eqgc import verify_against_discrete
    return verify_against_discrete(model, g, "edge")
