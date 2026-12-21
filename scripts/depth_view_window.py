"""Display BGR depth previews without requiring OpenCV's HighGUI build.

Only the preview window is affected; images and policy observations are unchanged.
"""
from __future__ import annotations


class DepthViewWindow:
    def __init__(self, title: str, *, cv2_module):
        self._cv2 = cv2_module
        self._title = title
        self._closed = False
        self._root = None
        self._photo = None
        # Isaac environments commonly pin opencv-python-headless. It still
        # supports image conversion/resizing, but has no namedWindow/imshow.
        gui = next((line.split(":", 1)[1].strip()
                    for line in cv2_module.getBuildInformation().splitlines()
                    if line.strip().startswith("GUI:")), "")
        self.backend = "opencv"
        if gui and gui.upper() != "NONE":
            try:
                cv2_module.namedWindow(title, cv2_module.WINDOW_NORMAL)
            except cv2_module.error:
                self._create_tk_window()
        else:
            self._create_tk_window()
        print(f"[PLAY] Depth preview backend={self.backend}; Q/Esc or close window to exit.", flush=True)

    def _create_tk_window(self):
        import tkinter as tk
        from PIL import Image, ImageTk

        try:
            root = tk.Tk()
        except tk.TclError as error:
            raise RuntimeError(
                "Cannot open the depth preview on this display. "
                "Run in a desktop terminal, or omit --show_depth for playback without the preview."
            ) from error
        self.backend = "tk"
        self._root = root
        self._tk_error = tk.TclError
        self._image, self._image_tk = Image, ImageTk
        root.title(self._title)
        self._label = tk.Label(root, borderwidth=0)
        self._label.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        for key in ("<Key-q>", "<Key-Q>", "<Escape>"):
            root.bind(key, lambda event: self.close())
        root.update_idletasks()

    def show(self, image_bgr) -> bool:
        if self._closed:
            return False
        if self.backend == "opencv":
            self._cv2.imshow(self._title, image_bgr)
            if self._cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                self.close()
            return not self._closed
        try:
            image_rgb = self._image.fromarray(image_bgr[..., ::-1])
            self._photo = self._image_tk.PhotoImage(image=image_rgb, master=self._root)
            self._label.configure(image=self._photo)
            self._root.update_idletasks()
            self._root.update()
        except self._tk_error:
            self.close()
        return not self._closed

    def move(self, x: int, y: int):
        """Place two camera previews next to each other on the desktop."""
        if self._closed:
            return
        if self.backend == "opencv":
            self._cv2.moveWindow(self._title, int(x), int(y))
        else:
            self._root.geometry(f"+{int(x)}+{int(y)}")

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.backend == "opencv":
            try:
                self._cv2.destroyWindow(self._title)
            except self._cv2.error:
                pass
        elif self._root is not None:
            try:
                self._root.destroy()
            except self._tk_error:
                pass
            self._photo = None
