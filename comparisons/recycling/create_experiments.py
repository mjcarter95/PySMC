"""Write experiments.txt: one sample_stan_model.py command per Stan model for the recycling study.

By default every benchmark model with a gold standard; choose some with --models. Run each line
from any directory, for example with GNU parallel:

    python create_experiments.py --models arma student_t
    parallel -j 4 < experiments.txt

Results go in recycling/results/, laid out like the test suite.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stan_experiments import write_experiments_file  # noqa: E402

MODELS = None  # every benchmark model

if __name__ == "__main__":
    write_experiments_file(Path(__file__).parent, MODELS, __doc__)
