def strength(chromosome):
    """
    Objective function from the problem:
    S = (M × 0.8) + (T × 1.5) + (L × 0.2) + (F × 0.5)
    Returns 0 if constraints are violated.
    """
    c = chromosome
    if not c.is_feasible():
        return 0.0
    return (c.M * 0.8) + (c.T * 1.5) + (c.L * 0.2) + (c.F * 0.5)