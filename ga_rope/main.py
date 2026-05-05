from ga_engine import run_ga
from fitness import strength

def main():
    print("=" * 75)
    print("   Genetic Algorithm — Rope Strength Optimization (Test-2B)")
    print("=" * 75)

    POP_SIZE    = 50
    GENERATIONS = 100
    MUTATION    = 0.15

    print(f"\nConfig: population={POP_SIZE}, generations={GENERATIONS}, "
          f"mutation_rate={MUTATION}\n")

    best_rope, best_strength = run_ga(POP_SIZE, GENERATIONS, MUTATION)

    print("\n" + "=" * 75)
    print("OPTIMAL ROPE FOUND:")
    print(f"  Material composition (M) : {best_rope.M:.2f}%")
    print(f"  Thickness (T)            : {best_rope.T:.2f} mm")
    print(f"  Length (L)               : {best_rope.L:.2f} m")
    print(f"  Twist factor (F)         : {best_rope.F:.2f} twists/m")
    print(f"\n  Strength (S)             : {best_strength:.4f}")
    print(f"  Constraints satisfied    : {best_rope.is_feasible()}")
    print("=" * 75)

if __name__ == "__main__":
    main()