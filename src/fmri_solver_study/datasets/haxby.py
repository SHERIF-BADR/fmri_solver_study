from pathlib import Path


def fetch_haxby_dataset(
    subjects: tuple[int, ...] = (2,),
    data_dir: str | Path | None = None,
):
    """Fetch Haxby data or retrieve it from Nilearn's local cache."""
    from nilearn.datasets import fetch_haxby

    return fetch_haxby(
        subjects=subjects,
        data_dir=data_dir,
        verbose=1,
    )
