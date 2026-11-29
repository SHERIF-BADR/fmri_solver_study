
from pathlib import Path
from nilearn.datasets import fetch_haxby 


def fetch_haxby_dataset(
    subjects: tuple[int, ...] = (2,),
    data_dir: str | Path | None = None,
):
    """
    Fetch the Haxby dataset or retrieve it from the local cache.

    Parameters
    ----------
    subjects : tuple[int, ...]
        Subject IDs to retrieve. Defaults to subject 2.

    data_dir : str or Path or None
        Dataset storage directory. If None, Nilearn uses
        its default data directory.

    Returns
    -------
    Bunch
        Dataset information and paths to the corresponding files.
    """

    dataset = fetch_haxby(
        subjects=subjects,
        data_dir=data_dir,
        verbose=1,
    )

    return dataset
