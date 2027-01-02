"""Independent classical GF(2) symbolic interpreter for parity controls."""


from collections.abc import Iterable


def lower_parity(lines: Iterable[str], mask_width: int, temp: int) -> tuple[list[str], int]:
    out = []
    expr = None
    macros = 0
    for line in lines:
        g = line.split()
        if g == ["BIT_STORE0", f"b{temp}"]:
            expr = 0
            macros += 1
        elif g[0] == "BIT_INVERT":
            if len(g) != 4 or g[1] != f"b{temp}" or g[2] != "if" or expr is None:
                raise ValueError("invalid parity")
            i = int(g[3][1:])
            if not 0 <= i < mask_width:
                raise ValueError("not an immutable mask")
            expr ^= 1 << i
        elif f"b{temp}" in g:
            if (
                g[0] not in ("NEG", "Z", "CZ", "CCZ")
                or g[-2:] != ["if", f"b{temp}"]
                or expr is None
            ):
                raise ValueError("invalid parity consumer")
            for i in range(mask_width):
                if expr >> i & 1:
                    out.append(" ".join([*g[:-1], f"b{i}"]))
            expr = None
        else:
            out.append(line)
    if expr is not None:
        raise ValueError("unused parity")
    return out, macros
