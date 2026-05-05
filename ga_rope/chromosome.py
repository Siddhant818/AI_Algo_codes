import random

class Chromosome:
    """Represents one candidate rope solution."""

    # Parameter ranges
    M_RANGE = (0, 100)    # Material composition %
    T_RANGE = (10, 50)    # Thickness mm
    L_RANGE = (10, 100)   # Length meters
    F_RANGE = (5, 20)     # Twist factor

    def __init__(self, M=None, T=None, L=None, F=None):
        self.M = M if M is not None else random.uniform(*self.M_RANGE)
        self.T = T if T is not None else random.uniform(*self.T_RANGE)
        self.L = L if L is not None else random.uniform(*self.L_RANGE)
        self.F = F if F is not None else random.uniform(*self.F_RANGE)

    def is_feasible(self):
        """Check all constraints from the problem statement."""
        return (
            self.M >= 20 and        # At least 20% high-strength fibers
            self.T <= 40 and        # Thickness must not exceed 40mm
            self.L >= 20 and        # At least 20 meters long
            self.F >= 10            # At least 10 twists per meter
        )

    def repair(self):
        """Clamp values to satisfy all constraints."""
        self.M = max(self.M, 20)
        self.T = min(self.T, 40)
        self.L = max(self.L, 20)
        self.F = max(self.F, 10)

    def __repr__(self):
        return (f"Rope(M={self.M:.2f}%, T={self.T:.2f}mm, "
                f"L={self.L:.2f}m, F={self.F:.2f} twists/m)")