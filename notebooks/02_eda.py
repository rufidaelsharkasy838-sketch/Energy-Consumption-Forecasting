"""Stage 2: EDA outputs are produced by the Spark hourly/daily/weekly/monthly aggregations."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).parents[1] / 'src' / 'pipeline.py'), run_name='__main__')
