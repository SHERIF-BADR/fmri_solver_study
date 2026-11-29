from nilearn.maskers import NiftiMasker


def extract_voxel_data(func_img, mask_img):
    """
    Extract voxel time series using a subject-specific mask.
    """

    masker = NiftiMasker(
        mask_img=mask_img,
        standardize=None,
        detrend=False,
    )

    X = masker.fit_transform(func_img)

    return X, masker