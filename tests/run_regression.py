"""Save an auditable regression report; no publication files are overwritten."""
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
dest = ROOT / 'qa'
dest.mkdir(exist_ok=True)
suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_*.py')
with (dest / 'optimization_regression.log').open('w', encoding='utf-8') as stream:
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
packages = {}
for name in ['numpy', 'scipy', 'osqp', 'threadpoolctl']:
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
report = dict(passed=result.wasSuccessful() and not result.skipped,
              test_methods=result.testsRun, skipped=[str(item) for item in result.skipped],
              failures=[str(test) for test, _ in result.failures], errors=[str(test) for test, _ in result.errors],
              python=sys.version, packages=packages,
              scope='Regression and short integration checks only; no rerun of the publication evaluation',
              publication_percentages_recomputed=False)
(dest / 'optimization_regression.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
if not report['passed']:
    raise SystemExit('Regression incomplete or failed; see qa/optimization_regression.log')
