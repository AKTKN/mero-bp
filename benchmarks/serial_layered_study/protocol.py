"""Study arms. Decoder labels never choose shots or random keys."""

from dataclasses import asdict, dataclass, field

from mero_bp.study import Policy

CAP = 256
PRIMARY = ("flooding", "serial", "greedy", "timeblock")
HISTORY = ("serial", "greedy", "timeblock")


@dataclass(frozen=True)
class Arm:
    name: str
    schedule: str
    order: str = "alternating"
    memory: str = "none"
    tilt: float = 0.0
    clip: float = 128.0
    ramp: bool = False
    alternate: str | None = None
    policy: Policy = field(default_factory=lambda: Policy(cap=CAP))

    def record(self):
        return asdict(self)


def controls(code):
    arms = [Arm("flooding", "flooding", "fixed")]
    for source in HISTORY:
        arms += [
            Arm(source, source),
            Arm(source + "_fixed", source, "fixed"),
            Arm(source + "_random", source, "random"),
        ]
        if code == "bb144":
            arms.append(Arm(source + "_native", source + "_native"))
    arms += [
        Arm("wavefront", "wavefront"),
        Arm("sparse2", "sparse2"),
        Arm("serial_clip20", "serial", clip=20),
        Arm("serial_ramp", "serial", ramp=True),
    ]
    for source in PRIMARY:
        arms += [Arm(f"{source}_{m}", source, memory=m) for m in ("constant", "adaptive")]
        arms += [Arm(source + "_tilt", source, tilt=1), Arm(source + "_weak", source, tilt=0.5)]
    for source in HISTORY:
        arms += [Arm(f"{source}_{m}", source, memory=m) for m in ("track", "pulse")]
    for source, target in (("greedy", "timeblock"), ("timeblock", "greedy"), ("serial", "greedy")):
        arms.append(
            Arm(source + "_switch", source, alternate=target, policy=Policy(cap=CAP, switch_at=128))
        )
    return arms
