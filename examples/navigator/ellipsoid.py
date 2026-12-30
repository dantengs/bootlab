"""A four-dimensional model with a known support function. No conic solver needed."""
from decimal import Decimal as D

from bootlab.navigator import Axis, Sample, Task, run


class Ellipsoid:
    axes = {
        "x": Axis("0.1", -3, 3, 1, "1e-6"),
        "y": Axis("-0.2", -5, 5, 2, "1e-6"),
        "z": Axis(1, -10, 10, 4, "1e-6"),
        "w": Axis(2, -20, 20, 8, "1e-6"),
    }
    has_gradient = False

    def contains(self, point):
        return True  # The open box already enforces this model's domain.

    def evaluate(self, points, *, gradient, cold, witness):
        for point in points:
            f = sum((v/self.axes[k].scale)**2 for k, v in point.items()) - 1
            yield Sample(point, f, D(0), "Solved", {"equation": "sum((x/scale)^2) - 1"})


if __name__ == "__main__":
    model = Ellipsoid()
    target = Task("extremum", {"x": 3, "y": -2, "w": "1.25"})
    result = run(model, target)
    support = result["verified"][0]["linear_objective"]
    # min(3x - 2y + 1.25w) = -sqrt(3^2 + 4^2 + 10^2).
    assert abs(support + D(125).sqrt()) < D("1e-8")
    print("Minimum", support)

    arc = run(model, Task("trace", {"x": 1}, plane=("x", "y"), segments=3))
    assert arc["frozen"] == {"z": D(1), "w": D(2)}
    print("Fixed coordinates", arc["frozen"])
    for root in arc["verified"]:
        print(root["point"])
