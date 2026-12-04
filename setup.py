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
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix in {".yaml", ".csv"}:
                destination = target / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                copy2(path, destination)


setup(cmdclass={"build_py": BuildWithSuiteConfig})
