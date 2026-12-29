"""Phase 8 importer module calling `p8_helper_div_scale` for `--include-imports` tests."""

from p8_audit_imported_helper import p8_helper_div_scale


@export
def p8_local_entry(x: Int, d: Int) -> Int:
    return p8_helper_div_scale(x, d) + x // d


def main():
    var res = p8_local_entry(16, 4)
    _ = res
