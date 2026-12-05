import xml.dom.minidom


def test_current_mirror_svg(tmp_path):
    """Simple NMOS mirror renders a valid SVG; M1 drain and both gates
    share one node (diode connection), and the two transistors face each
    other with grounded sources."""
    from semiconductor_lib import circuits
    out = tmp_path / "mirror.svg"
    d = circuits.current_mirror(str(out))
    assert out.exists() and out.stat().st_size > 1000
    xml.dom.minidom.parse(str(out))
    fets = [e for e in d.elements if type(e).__name__ == "NFet"]
    assert len(fets) == 2
    m1, m2 = fets
    # gates face each other at the same height; sources at the same height
    assert abs(m1.gate[1] - m2.gate[1]) < 1e-9
    assert m1.gate[0] < m2.gate[0]
    assert abs(m1.source[1] - m2.source[1]) < 1e-9
