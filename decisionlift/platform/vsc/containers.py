"""Seal/verify compact decision runtimes and retire only a verified redundant environment.

Images/wrappers remain on PROJECT. Building uses the site's hpc-container-wrapper
0.4.2 in scratch. This module never downloads weights, installs packages or submits jobs.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.features.catalog import SELF_HOSTED
from decisionlift.platform.vsc import runtime_profiles
from decisionlift.platform.vsc.maintenance import reject_links, require_idle_vsc

MARKER = "_JEVPFN_CONTAINER.json"
WRAPPER_POLICY_VERSION = 2
PREDICTORS = (
    "catboost",
    "tabpfn_3_5",
    "tabicl_v2",
    "limix_2",
    "kumo_tabular",
    "linear",
    "lightgbm",
    "tabstar",
    "contexttab",
    "ag_mm",
)
RUNTIMES = (*SELF_HOSTED, *PREDICTORS, "e5_tar")


def container_dir(provider, *, profile=None):
    if provider not in RUNTIMES:
        raise ValueError("Unknown decision provider")
    base = paths.checkpoints_dir().parent / "containers"
    profile = runtime_profiles.selected(profile)
    leaf = "tabstar-v1p1" if provider == "tabstar" else provider
    return base / leaf if profile == runtime_profiles.LEGACY else base / profile / leaf


def native_dir(provider):
    container_dir(provider)  # Validate before constructing the maintenance target.
    return paths.checkpoints_dir().parent / "environments" / provider


def _link_target(path):
    """Use the same lexical identity when sealing and checking copied links.

    Tykky emits image paths such as ``bin//python``. Path normalization removes
    redundant separators without resolving an image-only path on the host.
    """
    target = os.readlink(path)
    if os.name == "nt" and target.startswith("\\\\?\\"):
        target = target[4:]
    return Path(target)


def files(folder, *, link_root=None):
    """Hash image bytes and wrapper links without following image-only executable paths."""
    result = {}
    root = folder.resolve()
    config_file = folder / "share/conf.yaml"
    image_root = (
        (yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}).get("installation_path")
        if config_file.exists()
        else None
    )
    for path in sorted(folder.rglob("*")):
        if path.name in {MARKER, "retired_source.json"}:
            continue
        if path.is_symlink():
            target = _link_target(path)
            internal = path.resolve().is_relative_to(root) or (
                link_root is not None and path.resolve().is_relative_to(Path(link_root).resolve())
            )
            # hpc-container-wrapper deliberately points _bin/* at paths mounted
            # INSIDE its image; after retirement they need not exist on the host.
            image_link = (
                path.relative_to(folder).parts[0] == "_bin"
                and image_root
                and target.is_absolute()
                and ".." not in target.parts
                and target.is_relative_to(Path(image_root))
            )
            if not internal and not image_link:
                raise ValueError("Container wrapper has an external symlink")
            result[path.relative_to(folder).as_posix()] = digest({"symlink": str(target)})
            continue
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = file_sha256(path)
    if not any(p.endswith(".sif") for p in result) or not any(p.endswith(".sqfs") for p in result):
        raise ValueError("Expected a complete container plus SquashFS installation image")
    if "bin/python" not in result:
        raise ValueError("Container Python wrapper is absent")
    return result


def probe(python, sentinel=None):
    from decisionlift.platform.vsc.control_runtime import child_environment, host_step_command

    code = (
        "import json,sys,os,platform,importlib.metadata as m; from pathlib import Path; "
        "import src; import importlib.util; "
        "torch=__import__('torch') if importlib.util.find_spec('torch') else None; "
        "print('DECISIONLIFT_RUNTIME='+json.dumps(dict(python=platform.python_version(),"
        "prefix=sys.prefix, source=str(Path(src.__file__).resolve()), "
        "torch_cuda=torch.version.cuda if torch else None, "
        "project_visible=(Path(os.environ['DECISIONLIFT_STAGING_ROOT'])/'DecisionLift/checkpoints').is_dir(), "
        "sentinel_visible=Path(sys.argv[1]).exists() if sys.argv[1] else False, "
        "packages={d.metadata['Name']:d.version for d in m.distributions() if d.metadata['Name']})))"
    )
    output = subprocess.check_output(
        host_step_command([str(python), "-I", "-c", code, str(sentinel or "")]),
        env=child_environment(), text=True, timeout=180
    )
    records = [
        line.partition("=")[2] for line in output.splitlines() if line.startswith("DECISIONLIFT_RUNTIME=")
    ]
    if len(records) != 1:
        raise ValueError("Container runtime did not return one unambiguous receipt")
    runtime = json.loads(records[0])
    if not runtime["python"].startswith("3.12."):
        raise ValueError("Container must use Python 3.12")
    if not runtime["project_visible"]:
        raise ValueError("Container cannot access PROJECT checkpoints")
    if Path(runtime["source"]).parent != (paths.REPO_ROOT / "src").resolve():
        raise ValueError("Container imports a different project checkout")
    return runtime


def seal(provider, *, wrapped_existing=False, profile=None):
    if not paths.on_vsc() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Seal a container in its VSC build allocation")
    profile = runtime_profiles.selected(profile)
    folder = reject_links(container_dir(provider, profile=profile))
    paths.require_project_output(folder)
    if (folder / MARKER).exists():
        raise ValueError("A sealed container already exists; do not replace it")
    sentinel = None
    baseline = None
    try:
        if wrapped_existing:
            original = reject_links(native_dir(provider))
            baseline = probe(original / "bin/python")
            sentinel = original / f".decisionlift_source_only_{uuid4().hex}"
            sentinel.write_text(
                "Must not be visible inside the already-built image", encoding="utf-8"
            )
        runtime = probe(folder / "bin/python", sentinel)
        runtime_profiles.validate_build(runtime, profile)
        if runtime["sentinel_visible"]:
            raise ValueError(
                "Wrapper reads the unpacked source instead of hiding it with the image"
            )
        if baseline and runtime["packages"] != baseline["packages"]:
            raise ValueError("Packed runtime package versions differ from the original")
        manifest = {
            "schema": "jevpfn.container.v1",
            "provider": provider,
            "runtime_profile": profile,
            "created_utc": datetime.now(UTC).isoformat(),
            "wrapper_module": "hpc-container-wrapper/0.4.2",
            "wrapped_existing": wrapped_existing,
            "runtime": runtime,
            "files": files(folder),
        }
        manifest["container_id"] = digest(manifest)
        write_json(folder / MARKER, manifest)
        return manifest
    finally:
        if sentinel is not None:
            sentinel.unlink(missing_ok=True)


def verify(provider, *, profile=None):
    profile = runtime_profiles.selected(profile)
    folder = reject_links(container_dir(provider, profile=profile))
    manifest = json.loads((folder / MARKER).read_text(encoding="utf-8"))
    if (
        manifest.get("provider") != provider
        or manifest.get("runtime_profile", runtime_profiles.LEGACY) != profile
        or manifest.get("schema") != "jevpfn.container.v1"
        or manifest.get("container_id")
        != digest({k: v for k, v in manifest.items() if k != "container_id"})
        or manifest.get("files") != files(folder)
    ):
        raise ValueError("Container fingerprint differs from its sealed receipt")
    runtime_profiles.validate_build(manifest.get("runtime", {}), profile)
    return manifest


def relocate(source, destination, *, source_view=None):
    """Reseal an already copied wrapper tree for native-filesystem execution.

    The caller copies a complete sealed tree first. Images are never modified; only
    host paths in small wrapper/config files and host-relative links can change.
    Conda's image-internal absolute prefix remains fixed and is mounted from the
    native image. A different prefix inside the SquashFS image would break Conda.
    """
    source, destination = reject_links(Path(source)), reject_links(Path(destination))
    view = Path(source_view) if source_view is not None else source
    if source_view is not None:
        from decisionlift.platform.vsc.control_runtime import host_view

        if view != host_view(source) or view == source:
            raise ValueError("Alternate source view is only the verified CPU image bind")
    if source.resolve() == destination.resolve():
        raise ValueError("Relocation requires a distinct copied destination")
    manifest = json.loads((source / MARKER).read_text(encoding="utf-8"))
    if source_view is not None and manifest.get("provider") != "control":
        raise ValueError("Only the CPU control image has an alternate host view")
    if manifest.get("container_id") != digest(
        {k: v for k, v in manifest.items() if k != "container_id"}
    ) or manifest.get("files") != (
        files(view, link_root=source) if source_view is not None else files(source)
    ):
        raise ValueError("Source container fingerprint differs from its seal")
    copied = json.loads((destination / MARKER).read_text(encoding="utf-8"))
    previous = copied.get("relocation", {})
    upgrade = False
    if previous.get("source_container_id") == manifest["container_id"]:
        if (
            copied.get("container_id")
            == digest({k: v for k, v in copied.items() if k != "container_id"})
            and copied.get("files") == files(destination)
            and previous.get("destination") == str(destination)
        ):
            if previous.get("wrapper_policy_version") == WRAPPER_POLICY_VERSION:
                return copied
            upgrade = True
        else:
            raise ValueError("Previously relocated container has changed")
    if not upgrade and copied != manifest:
        raise ValueError("Destination is not the unmodified copied source seal")
    # Check copied bytes before rewriting links that still point inside source.
    expected = copied["files"] if upgrade else manifest["files"]
    actual = {}
    for path in sorted(destination.rglob("*")):
        if path.name in {MARKER, "retired_source.json"}:
            continue
        if path.is_symlink():
            actual[path.relative_to(destination).as_posix()] = digest(
                {"symlink": str(_link_target(path))}
            )
        elif path.is_file():
            actual[path.relative_to(destination).as_posix()] = file_sha256(path)
    if actual != expected:
        changed = sorted(
            k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
        )
        raise ValueError(
            "Destination bytes differ from the sealed source: "
            + ", ".join(changed[:20])
            + (f" (+{len(changed) - 20} more)" if len(changed) > 20 else "")
        )
    config = view / "share/conf.yaml"
    image_root = (
        ((yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("installation_path"))
        if config.exists()
        else None
    )
    old, new = str(source), str(destination)
    rewritten = []
    for path in sorted(destination.rglob("*")):
        if path.name in {MARKER, "retired_source.json"}:
            continue
        if path.is_symlink():
            target = _link_target(path)
            if image_root and target.is_absolute() and target.is_relative_to(Path(image_root)):
                continue
            if target.is_absolute() and target.is_relative_to(source):
                path.unlink()
                path.symlink_to(destination / target.relative_to(source))
                rewritten.append(path.relative_to(destination).as_posix())
        elif path.is_file() and path.suffix not in {".sif", ".sqfs"}:
            if path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("Unrecognized large nonimage file in container wrapper")
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise ValueError("Unrecognized binary nonimage file in container wrapper") from None
            protected = "__JEVPFN_IMAGE_INTERNAL_PREFIX__"
            if protected in text:
                raise ValueError("Reserved relocation placeholder in wrapper")
            edited = text.replace(str(image_root), protected) if image_root else text
            edited = edited.replace(old, new)
            if path.name == "common.sh":
                guard = "if  grep -q 'singularity/mnt/session\\|apptainer/mnt/session' /proc/self/mountinfo ;then"
                nested = "if  grep -q 'singularity/mnt/session\\|apptainer/mnt/session' /proc/self/mountinfo && [[ -e \"$INSTALLATION_PATH\" ]]; then"
                if guard in edited:
                    edited = edited.replace(guard, nested)
                elif "_CW_IN_CONTAINER" in edited and nested not in edited:
                    raise ValueError(
                        "Tykky container guard changed; review before enabling nested launch"
                    )
            if image_root:
                edited = edited.replace(protected, str(image_root))
            if edited != text:
                path.write_text(edited, encoding="utf-8", newline="\n")
                rewritten.append(path.relative_to(destination).as_posix())
    result = {
        **manifest,
        "files": files(destination),
        "relocation": {
            "source_container_id": manifest["container_id"],
            "source": str(source),
            "destination": str(destination),
            "rewritten_host_files": sorted(
                set(previous.get("rewritten_host_files", [])) | set(rewritten)
            ),
            "image_internal_prefix_preserved": image_root,
            "wrapper_policy_version": WRAPPER_POLICY_VERSION,
        },
    }
    result["container_id"] = digest({k: v for k, v in result.items() if k != "container_id"})
    write_json(destination / MARKER, result)
    return result


def active_identity():
    """The job launcher verifies image bytes before exposing this immutable identity."""
    provider = os.environ.get("DECISIONLIFT_CONTAINER_PROVIDER")
    if not provider:
        return None
    manifest = json.loads((container_dir(provider) / MARKER).read_text(encoding="utf-8"))
    profile = runtime_profiles.selected()
    if manifest.get("runtime_profile", runtime_profiles.LEGACY) != profile:
        raise ValueError("Active container has the wrong hardware profile")
    runtime_profiles.validate_build(manifest.get("runtime", {}), profile)
    if manifest.get("container_id") != os.environ.get("DECISIONLIFT_CONTAINER_ID") or manifest[
        "container_id"
    ] != digest({k: v for k, v in manifest.items() if k != "container_id"}):
        raise ValueError("Active container does not match its verified launch identity")
    identity = {
        "provider": provider,
        "runtime_profile": manifest.get("runtime_profile", runtime_profiles.LEGACY),
        "container_id": manifest["container_id"],
        "files": manifest["files"],
        "wrapper_module": manifest["wrapper_module"],
    }
    if "relocation" in manifest:
        identity["relocation"] = manifest["relocation"]
    return identity


def _retirement_image_matches(provider, image, manifest):
    """Bind native-GPFS GPU evidence to its exact, still-verified durable image.

    Relocation changes wrapper paths and therefore the container ID. It never
    changes image bytes. A claimed source ID alone is insufficient: verify the
    current native seal, recorded identity, approved workspace and both images.
    """
    if image.get("container_id") == manifest["container_id"]:
        return True
    relocation = image.get("relocation")
    if not isinstance(relocation, dict) or (
        relocation.get("source_container_id") != manifest["container_id"]
        or manifest.get("runtime_profile") != runtime_profiles.BLACKWELL
    ):
        return False
    from decisionlift.platform.vsc.scratch_stage import roots

    durable, work = roots(provider)
    source = container_dir(provider)
    destination = work / source.relative_to(durable)
    if (
        durable != paths.checkpoints_dir().parent
        or relocation.get("source") != str(source)
        or relocation.get("destination") != str(destination)
    ):
        return False
    destination = reject_links(destination)
    copied = json.loads((destination / MARKER).read_text(encoding="utf-8"))
    if (
        copied.get("schema") != "jevpfn.container.v1"
        or copied.get("provider") != provider
        or copied.get("runtime_profile") != runtime_profiles.BLACKWELL
        or copied.get("container_id")
        != digest({k: v for k, v in copied.items() if k != "container_id"})
        or copied.get("files") != files(destination)
        or any(
            image.get(k) != copied.get(k)
            for k in (
                "container_id",
                "provider",
                "runtime_profile",
                "files",
                "wrapper_module",
                "relocation",
            )
        )
    ):
        return False
    runtime_profiles.validate_build(copied.get("runtime", {}), runtime_profiles.BLACKWELL)
    source_images = {k: v for k, v in manifest["files"].items() if k.endswith((".sif", ".sqfs"))}
    native_images = {k: v for k, v in copied["files"].items() if k.endswith((".sif", ".sqfs"))}
    return source_images == native_images


def inventory():
    """Count only DecisionLift runtime entries; shared-project quota must be checked separately."""
    records = []
    for provider in RUNTIMES:
        native, image = native_dir(provider), container_dir(provider)
        native_entries = list(native.rglob("*")) if native.is_dir() else []
        image_entries = list(image.rglob("*")) if image.is_dir() else []
        records.append(
            {
                "provider": provider,
                "native_path": str(native),
                "native_entries": len(native_entries),
                "native_python_present": (native / "bin/python").exists(),
                "container_entries": len(image_entries),
                "sealed_container_present": (image / MARKER).is_file(),
                "retirement_recorded": (image / "retired_source.json").is_file(),
            }
        )
    return {"scope": "DecisionLift only; not other projects or a quota measurement", "providers": records}


def retire(provider, *, apply=False, writers_stopped=False, allow_replacement=False):
    """Retire only a wrapped source whose same image passed real GPU contracts."""
    manifest = verify(provider)
    target = reject_links(native_dir(provider))
    if not manifest["wrapped_existing"] and not allow_replacement:
        raise ValueError(
            "New container: use --allow-replacement to retire its obsolete/partial native environment after GPU verification"
        )
    evidence = []
    root = paths.manifests_dir("0") / "before_extraction" / "gpu_contracts"
    for p in root.glob("*.json"):
        report = json.loads(p.read_text(encoding="utf-8"))
        image = (
            report.get("settings", {}).get("request_configuration", {}).get("execution_container")
            or {}
        )
        if (
            report.get("provider") == provider
            and report.get("status") == "gpu_contracts_passed_requires_review"
            and report.get("runtime_token_count_parity") is True
            and _retirement_image_matches(provider, image, manifest)
            and report.get("settings_sha256") == digest(report.get("settings", {}))
            and report.get("semantic_diagnostics", {}).get("passed") is True
        ):
            evidence.append(str(p))
    if provider in PREDICTORS:
        root = paths.phase_path("B0", "manifests")
        for p in root.glob(f"predictor_{provider}_*.json"):
            report = json.loads(p.read_text(encoding="utf-8"))
            if (
                report.get("model") == provider
                and report.get("status") == "predictor_contracts_passed_requires_full_fold_profile"
                and _retirement_image_matches(
                    provider, report.get("execution_container", {}), manifest
                )
                and report.get("settings_sha256") == digest(report.get("settings", {}))
            ):
                evidence.append(str(p))
    result = {
        "action": "retire_redundant_unpacked_environment",
        "path": str(target),
        "container": str(container_dir(provider)),
        "gpu_evidence": evidence,
        "applied": False,
        "native_entries_to_remove": sum(1 for _ in target.rglob("*")) if target.is_dir() else 0,
        "preserved": ["weights", "data", "outputs", "other_environments", "container"],
    }
    if not apply:
        return result
    if not writers_stopped or not evidence:
        raise ValueError(
            "Stop writers and first obtain passing GPU evidence for this exact container"
        )
    require_idle_vsc()
    expected = paths.checkpoints_dir().parent / "environments" / provider
    if target.resolve() != expected.resolve() or not target.resolve().is_relative_to(
        expected.parent.resolve()
    ):
        raise ValueError("Environment target is outside the selected PROJECT environment")
    if target.is_dir():
        if target.is_mount() or any(p.is_mount() for p in target.rglob("*") if not p.is_symlink()):
            raise ValueError("Environment contains a mount; retirement refused")
        shutil.rmtree(target)
    target.mkdir(exist_ok=True)  # Keep the empty image mount point for --mask wrappers.
    result["applied"] = True
    write_json(container_dir(provider) / "retired_source.json", result)
    return result


def discard_unsealed(provider, *, apply=False, writers_stopped=False):
    """Remove only one explicitly selected failed image, never a sealed runtime or weights."""
    folder = reject_links(container_dir(provider))
    paths.require_project_output(folder)
    if (folder / MARKER).exists() or (folder / MARKER).is_symlink():
        raise ValueError("A sealed container cannot be discarded as a failed build")
    if folder.exists() and not folder.is_dir():
        raise ValueError("Container destination is not a directory")
    result = {
        "action": "discard_unsealed_container",
        "provider": provider,
        "path": str(folder),
        "exists": folder.exists(),
        "applied": False,
        "preserved": ["weights", "native_environments", "data", "outputs", "other_containers"],
    }
    if not apply:
        return result
    if not writers_stopped:
        raise ValueError("Confirm writers stopped before removing a failed build")
    require_idle_vsc()
    if folder.is_dir():
        if folder.is_mount() or any(p.is_mount() for p in folder.rglob("*") if not p.is_symlink()):
            raise ValueError("Container contains a mount; removal refused")
        # Recheck after scheduler inspection; a completed build must never be removed.
        if (folder / MARKER).exists():
            raise ValueError("Container was sealed during inspection")
        shutil.rmtree(folder)
    result["applied"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("seal", "verify", "retire", "inventory", "discard-unsealed")
    )
    parser.add_argument("provider", choices=RUNTIMES, nargs="?")
    parser.add_argument("--wrapped-existing", action="store_true")
    parser.add_argument("--shell", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    parser.add_argument("--allow-replacement", action="store_true")
    parser.add_argument("--profile", choices=runtime_profiles.PROFILES)
    args = parser.parse_args()
    if args.profile:
        os.environ["DECISIONLIFT_RUNTIME_PROFILE"] = runtime_profiles.selected(args.profile)
    if args.action == "inventory":
        print(json.dumps(inventory(), indent=2))
        return
    if args.provider is None:
        parser.error("Select one provider")
    if args.shell and args.action != "verify":
        parser.error("--shell is for verified runtime selection only")
    if args.action == "seal":
        result = seal(args.provider, wrapped_existing=args.wrapped_existing)
    elif args.action == "verify":
        result = verify(args.provider)
    elif args.action == "discard-unsealed":
        result = discard_unsealed(
            args.provider, apply=args.apply, writers_stopped=args.writers_stopped
        )
    else:
        result = retire(
            args.provider,
            apply=args.apply,
            writers_stopped=args.writers_stopped,
            allow_replacement=args.allow_replacement,
        )
    if args.shell:
        print(f"export DECISIONLIFT_CONTAINER_PROVIDER={shlex.quote(args.provider)}")
        print(f"export DECISIONLIFT_CONTAINER_ID={shlex.quote(result['container_id'])}")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
