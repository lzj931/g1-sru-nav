"""Optional CPU OpenCV NS backend. Imported only when explicitly selected."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch


class OpenCVNSInpaint:
    def __init__(self, radius_px=3.0, workers=8):
        self.radius_px = float(radius_px)
        self.workers = workers
        self.opencv_version = cv2.__version__
        self._pool = None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _fill_chunk(self, depth, masks, output, indices):
        for i in indices:
            if masks[i].all():
                output[i].fill(0.)
            else:
                output[i] = cv2.inpaint(depth[i], masks[i].astype(np.uint8),
                                       self.radius_px, cv2.INPAINT_NS)

    @torch.no_grad()
    def __call__(self, depth, mask):
        # Inputs/outputs N,C=1,H,W; do not return CPU tensors to the policy.
        z = np.ascontiguousarray(depth.detach().cpu().numpy()[:, 0], dtype=np.float32)
        masks = mask.detach().cpu().numpy()[:, 0].astype(bool)
        filled = z.copy()
        indices = np.flatnonzero(masks.any(axis=(1, 2)))
        if len(indices) < 16 or self.workers == 1:
            self._fill_chunk(z, masks, filled, indices)
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='depth-ns')
            futures = [self._pool.submit(self._fill_chunk, z, masks, filled, chunk)
                       for chunk in np.array_split(indices, min(self.workers, len(indices)))]
            for future in futures:
                future.result()
        return torch.from_numpy(filled[:, None]).to(depth.device)
