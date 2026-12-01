"""Stage 1: complete-data loading, schema, cleaning, quality checks, calendar join."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).parents[1] / 'src' / 'pipeline.py'), run_name='__main__')
