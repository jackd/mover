"""Unit tests for structured-comment -> pure-Mojo desugaring."""

from __future__ import annotations

from mover.desugar import desugar_mojo_source


def test_desugar_signature_requires_ensures_and_inline_axiom() -> None:
    src = '''"""Doc."""

# @requires x >= 0
# @ensures result >= 0
@no_inline
def f(x: Int) -> Int:
    # @axiom("non-neg") x >= 0
    return x // 4
'''
    res = desugar_mojo_source(src)
    assert res.directive_count == 3
    assert "from mover import" in res.source
    assert "    requires(x >= 0)" in res.source
    assert '    axiom["non-neg"](x >= 0)' in res.source
    assert "    var __mover_result = x // 4" in res.source
    assert "    ensures(__mover_result >= 0)" in res.source
    assert "    return __mover_result" in res.source
