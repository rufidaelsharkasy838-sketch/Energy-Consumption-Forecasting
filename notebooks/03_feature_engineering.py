"""Stage 3: lag, rolling, calendar, and chronological split features."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).parents[1] / 'src' / 'pipeline.py'), run_name='__main__')
