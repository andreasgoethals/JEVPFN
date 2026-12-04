"""Include the canonical suite configuration in wheels without duplicating it in the source tree."""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithSuiteConfig(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "config"
        target = Path(self.build_lib) / "decisionlift" / "suites" / "_config"
        public = {p.relative_to(source): p for p in source.rglob("*")
                  if p.is_file() and not p.is_symlink() and p.suffix in {".yaml", ".csv"}
                  and ".local." not in p.name and not any(part.startswith(".") for part in p.relative_to(source).parts)}
        if target.is_symlink():
            raise ValueError("The generated suite configuration directory must be inside the build tree")
        for prior in target.rglob("*"):
            if (prior.is_file() or prior.is_symlink()) and prior.relative_to(target) not in public:
                prior.unlink()
        for relative, path in sorted(public.items()):
            destination = target / relative
            if destination.is_symlink():
                raise ValueError(f"Unexpected link at packaged configuration {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, destination)



setup(cmdclass={"build_py": BuildWithSuiteConfig})
