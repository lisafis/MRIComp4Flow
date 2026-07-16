import os
import torch
import numpy as np

from PIL import Image
from monai.transforms import Compose, SpatialPad, CenterSpatialCrop


class BRATSVolumes(torch.utils.data.Dataset):
    def __init__(self, directory, mode='train', gen_type=None):
        """
        Expected filename format:
        BraTS-GLI-00005-100-t1n
            ├── slice_n.jp2
            ├── ...
            └── slice_m.jp2
        ├──BraTS-GLI-00005-100-t1c
            └── ...
        ├──BraTS-GLI-00005-100-t2w
            └── ...
        ├──BraTS-GLI-00005-100-t2f
            └── ...
        └──BraTS-GLI-00005-100-seg
            └── ...

        Important: numbers n, and m are not static. During the compression, the pipeline ignores 
        slices that contain background only. Therefore, n and m can be any arbitrary numbers with 
        n <= m
        """

        super().__init__()
        self.mode = mode
        self.directory = os.path.expanduser(directory)
        self.gentype = gen_type

        self.seqtypes = ['t1n', 't1c', 't2w', 't2f']
        self.seqtypes_set = set(self.seqtypes)

        self.spatial_transform = Compose([
            SpatialPad(spatial_size=(240, 240, 160)),
            CenterSpatialCrop(roi_size=(240, 240, 160)),
        ])

        self.database = []

        for root, dirs, _ in os.walk(self.directory):
            if len(dirs) == 4:
                datapoint = {}
                
                for dir_name in dirs:
                    seq_type = dir_name.split('-')[-1]

                    if seq_type in self.seqtypes_set:
                        datapoint[seq_type] = os.path.join(root, dir_name)
                
                if len(datapoint) > 0:
                    self.database.append(datapoint)

    def _get_dir_filenames(self, dir_path):
        return [os.path.join(dir_path,f) for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    
    def _get_slice_position(self, file_name):
        return file_name.split('/')[-1].split('_')[-1].split('.')[0]

    def _clip_and_normalize(self, img):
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

    def _load_modality(self, dir_path, is_seg=False):
        if is_seg:
            img = torch.zeros(1)
            return img.float()

        # Get filenames of all slices
        file_names = self._get_dir_filenames(dir_path)

        # Crate a placeholder for all slices
        image_3d = np.zeros((182, 218, 182))

        for file_name in file_names:
            # Load slice
            slice = np.array(Image.open(file_name))
            
            # Get slice position
            index = int(self._get_slice_position(file_name))

            # Insert slice on correct position
            image_3d[:, :, index] = slice
            
        image_3d = self._clip_and_normalize(image_3d)

        image_3d = np.expand_dims(image_3d, axis=0)

        image_3d = self.spatial_transform(image_3d)
        
        image_tensor = torch.as_tensor(image_3d)

        # Adjust shape to match the one used by the model: (182, 218, 182) -> (224, 224, 160)
        image_tensor = image_tensor[:, 8:-8, 8:-8, :]

        return image_tensor.float()


    def __getitem__(self, index):
        missing = 'none'
        subj = 'dummy_string'
        
        t1n = self._load_modality(dir_path=self.database[index]['t1n'])
        t1c = self._load_modality(dir_path=self.database[index]['t1c'])
        t2w = self._load_modality(dir_path=self.database[index]['t2w'])
        t2f = self._load_modality(dir_path=self.database[index]['t2f'])
        seg = self._load_modality(None, is_seg=True) # Ignore segmentation
        
        if self.mode in ['eval', 'auto']:
            subj = self.database[index].get('t1n', self.database[index].get('t2f', 'unknown'))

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

if __name__ == "__main__":
    import nibabel as nib
    volumes = BRATSVolumes(directory="/home/mriabets/Dataset/BraTS_compressed/ratio_10")
    image_3d = volumes.__getitem__(0)['t1c'].squeeze(0).numpy()

    nib.save(nib.Nifti1Image(image_3d, np.eye(4)), 'check_volume.nii.gz')