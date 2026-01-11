import os
import numpy as np
import tensorflow as tf
from PIL import Image
from scipy.ndimage import rotate, zoom
import cv2

class AugmentedDataGenerator(tf.keras.utils.Sequence):
    """
    Gerador de dados que carrega imagens e máscaras, com opção de aumentação de dados.
    """
    def __init__(self, img_dir, mask_dir, batch_size=8, img_size=(128, 128), shuffle=True, augment=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.augment = augment

        self.img_files_all = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
        self.mask_files_all = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])

        img_names = {os.path.splitext(f)[0] for f in self.img_files_all}
        mask_names = {os.path.splitext(f)[0] for f in self.mask_files_all}
        common_names = img_names.intersection(mask_names)

        self.img_files = sorted([f for f in self.img_files_all if os.path.splitext(f)[0] in common_names])
        self.mask_files = sorted([f for f in self.mask_files_all if os.path.splitext(f)[0] in common_names])

        if len(self.img_files) != len(self.mask_files):
             raise ValueError(f"Número de imagens ({len(self.img_files)}) e máscaras ({len(self.mask_files)}) não correspondem.")

        self.indices = np.arange(len(self.img_files))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return len(self.img_files) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch_imgs = np.zeros((len(batch_indices), *self.img_size, 3), dtype=np.float32)
        batch_masks = np.zeros((len(batch_indices), *self.img_size, 1), dtype=np.float32)

        for i, idx in enumerate(batch_indices):
            try:
                img_path = os.path.join(self.img_dir, self.img_files[idx])
                img = Image.open(img_path).resize(self.img_size)
                img_array = np.array(img)

                if len(img_array.shape) == 2:
                    img_array = np.stack((img_array,) * 3, axis=-1)
                elif img_array.shape[2] == 4:
                    img_array = img_array[:, :, :3]

                img_array = img_array.astype(np.float32) / 255.0

                mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
                mask = Image.open(mask_path).resize(self.img_size)
                mask_array = np.array(mask)

                if len(mask_array.shape) == 3 and mask_array.shape[2] > 1:
                    mask_array = np.mean(mask_array, axis=2)
                mask_array = (mask_array > 128).astype(np.float32)

                if len(mask_array.shape) == 2:
                    mask_array = np.expand_dims(mask_array, axis=-1)

                batch_imgs[i] = img_array
                batch_masks[i] = mask_array
            except Exception as e:
                 print(f"Erro ao carregar índice {idx}: {e}")
                 batch_imgs[i] = np.zeros((*self.img_size, 3), dtype=np.float32)
                 batch_masks[i] = np.zeros((*self.img_size, 1), dtype=np.float32)

        if self.augment:
            batch_imgs, batch_masks = self._apply_augmentation(batch_imgs, batch_masks)

        return batch_imgs, batch_masks

    def _apply_augmentation(self, imgs, masks):
        for i in range(len(imgs)):
            if np.random.rand() > 0.5:
                angle = np.random.randint(-20, 20)
                imgs[i] = rotate(imgs[i], angle, reshape=False, order=1, mode='nearest')
                masks[i] = rotate(masks[i], angle, reshape=False, order=0, mode='nearest')
            if np.random.rand() > 0.7:
                imgs[i] = np.fliplr(imgs[i])
                masks[i] = np.fliplr(masks[i])
            if np.random.rand() > 0.6:
                brightness = np.random.uniform(0.8, 1.2)
                imgs[i] = np.clip(imgs[i] * brightness, 0, 1)
            if np.random.rand() > 0.8:
                zoom_factor = np.random.uniform(0.8, 1.2)
                imgs[i] = self._apply_zoom(imgs[i], (zoom_factor, zoom_factor, 1))
                masks[i] = self._apply_zoom(masks[i], (zoom_factor, zoom_factor, 1))
        return imgs, masks

    def _apply_zoom(self, image, zoom_tuple):
        h, w = image.shape[:2]
        zoomed = zoom(image, zoom_tuple, mode='nearest')
        zh, zw = zoomed.shape[:2]
        if zh > h and zw > w:
            start_h, start_w = (zh - h) // 2, (zw - w) // 2
            zoomed = zoomed[start_h:start_h+h, start_w:start_w+w]
        elif zh < h or zw < w:
            result = np.zeros_like(image)
            start_h, start_w = (h - zh) // 2, (w - zw) // 2
            result[start_h:start_h+zh, start_w:start_w+zw] = zoomed
            zoomed = result
        if zoomed.shape != image.shape:
             zoomed = cv2.resize(zoomed, (w, h), interpolation=cv2.INTER_NEAREST)
             if len(image.shape) == 3 and image.shape[2] == 1 and len(zoomed.shape) == 2:
                 zoomed = np.expand_dims(zoomed, axis=-1)
        return zoomed

def criar_geradores(pasta_img_treino, pasta_mask_treino, pasta_img_teste, pasta_mask_teste, batch_size=8, img_size=(128, 128)):
    geradores = {}
    try:
        train_gen = AugmentedDataGenerator(pasta_img_treino, pasta_mask_treino, batch_size, img_size, augment=True)
        geradores['treino'] = train_gen
    except Exception as e:
        print(f"Erro no gerador de treino: {e}")
    try:
        test_gen = AugmentedDataGenerator(pasta_img_teste, pasta_mask_teste, batch_size, img_size, shuffle=False, augment=False)
        geradores['teste'] = test_gen
    except Exception as e:
        print(f"Erro no gerador de teste: {e}")
    return geradores
