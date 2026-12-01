from quad_rules.TabulatedTri import TabulatedTri


class WorkuHickenZinggTri(TabulatedTri):
    """Fully symmetric rules of Worku, Hicken and Zingg (2024), via SummationByParts.jl (degrees 1 to 42)."""

    def __init__(self):
        super().__init__("worku-hicken-zingg")
