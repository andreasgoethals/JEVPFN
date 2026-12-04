"""Keep a bounded number of native working sets until their last consumer finishes."""

from decisionlift.platform.vsc.job_graph import dependencies
from decisionlift.platform.vsc.scheduling import cpu_cluster


def add_releases(steps, *, command_style=False):
    stages = [s for s in steps if s["name"].endswith("_scratch")]
    releases = []
    for stage in stages:
        runtime = stage["name"].removesuffix("_scratch")
        stage["workspace_stage"] = runtime
        consumers = {stage["name"]}
        while True:
            found = {s["name"] for s in steps if set(dependencies(s)) & consumers}
            if found <= consumers:
                break
            consumers.update(found)
        release = dict(
            name=runtime + "_release",
            cluster=cpu_cluster(),
            pool="transfer",
            workspace_release=runtime,
            terminal_dependencies=sorted(consumers),
        )
        if command_style:
            exports = [arg for arg in stage["command"] if arg.startswith("--export=")]
            release.update(
                depends_on=[],
                command=[
                    "sbatch",
                    "--parsable",
                    *exports,
                    "--clusters=" + cpu_cluster(),
                    "--partition=" + ("batch_graniterapids" if cpu_cluster() == "mindwell" else "batch"),
                    "scripts/slurm/0_scratch_release.slurm",
                    runtime,
                    "--apply",
                ],
            )
        else:
            release.update(
                dependencies=[],
                script="0_scratch_release.slurm",
                args=[runtime, "--apply"],
                flags=[arg for arg in stage.get("flags", []) if arg.startswith("--export=")],
            )
        releases.append(release)
    return [*steps, *releases]
