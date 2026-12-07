"""spark-submit entry point: ``launch.py <module> [args...]`` runs ``<module>.main(args)``.

Lets spark-submit run the package's modules (which use relative imports) on a cluster.
``--master`` is forwarded but ignored by ``getOrCreate`` once spark-submit has set it.
"""
import importlib
import sys

if __name__ == "__main__":
    importlib.import_module(sys.argv[1]).main(sys.argv[2:])
