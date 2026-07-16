import torch
import torch.utils.data
import numpy as np
import os
import nibabel

from monai.transforms import Compose, SpatialPad, CenterSpatialCrop


class BRATSVolumes(torch.utils.data.Dataset):
    def __init__(self, directory, mode='train', gen_type=None):
        """
        Expected filename format:
        BraTS-GLI-00005-100-t1n.nii.gz
        BraTS-GLI-00005-100-t1c.nii.gz
        BraTS-GLI-00005-100-t2w.nii.gz
        BraTS-GLI-00005-100-t2f.nii.gz
        BraTS-GLI-00005-100-seg.nii.gz
        """

        super().__init__()
        self.mode = mode
        self.directory = os.path.expanduser(directory)
        self.gentype = gen_type

        self.seqtypes = ['t1n', 't1c', 't2w', 't2f', 'seg']
        self.seqtypes_set = set(self.seqtypes)

        #monai transform
        self.spatial_transform = Compose([
            SpatialPad(spatial_size=(240, 240, 160)),
            CenterSpatialCrop(roi_size=(240, 240, 160)),
        ])

        self.database = []

        for root, dirs, files in os.walk(self.directory):
            if not dirs:  # only leaf directories
                datapoint = {}
                files.sort()

                for f in files:
                    filename = os.path.basename(f)

                    if filename.endswith('.nii.gz'):
                        seqtype = filename.replace('.nii.gz', '').split('-')[-1]

                        if seqtype in self.seqtypes_set:
                            datapoint[seqtype] = os.path.join(root, f)

                if len(datapoint) > 0:
                    self.database.append(datapoint)

    def __getitem__(self, idx):
        filedict = self.database[idx]
        missing = 'none'

        def load_modality(key, is_seg=False):
            nonlocal missing

            if key in filedict:
                import time
                for attempt in range(5):
                    try:
                        img_np = nibabel.load(filedict[key]).get_fdata()
                        break
                    except Exception as e:
                        if attempt == 4:
                            raise
                        print(f"NFS read failed for {filedict[key]}, retrying ({attempt+1}/5)...")
                        time.sleep(3)

                if not is_seg:
                    img_np = clip_and_normalize(img_np)

                # add channel dim before applying monai
                img_np = np.expand_dims(img_np, axis=0)  # → (1, H, W, D)

                # apply monai transform
                img_np = self.spatial_transform(img_np)

                img = torch.as_tensor(img_np)

                # Keep outputsize unchanged
                img = img[:, 8:-8, 8:-8, :]  # → (1, 224, 224, 160)

            else:
                missing = key
                img = torch.zeros(1)

            return img.float()

        t1n = load_modality('t1n')
        t1c = load_modality('t1c')
        t2w = load_modality('t2w')
        t2f = load_modality('t2f')

        seg = load_modality('seg', is_seg=True)

        if self.mode in ['eval', 'auto']:
            if 't1n' in filedict:
                subj = filedict['t1n']
            else:
                subj = filedict.get('t2f', 'unknown')
        else:
            subj = 'dummy_string'

        return {
            't1n': t1n,
            't1c': t1c,
            't2w': t2w,
            't2f': t2f,
            'seg': seg,
            'missing': missing,
            'subj': subj
        }

    def __len__(self):
        return len(self.database)


def clip_and_normalize(img):
    img_clipped = np.clip(
        img,
        np.quantile(img, 0.001),
        np.quantile(img, 0.999)
    )

    img_normalized = (
        (img_clipped - np.min(img_clipped)) /
        (np.max(img_clipped) - np.min(img_clipped) + 1e-8)
    )

    return img_normalized