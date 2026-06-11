import os
import pickle
import tkinter as tk

import numpy as np

from network import Network


W = H = 28
SCALE = 32
SIDEBAR_W = 200


class MNISTDigitDrawer(tk.Tk):
    def __init__(self, net: Network):
        super().__init__()
        self.net = net
        self.title("MNIST digit drawer")
        self.colors = np.zeros((W, H), dtype=np.float64)
        self.mouse_pressed = 0
        self.mx = 0
        self.my = 0

        cw, ch = W * SCALE, H * SCALE
        outer = tk.Frame(self)
        outer.pack(fill="both", expand=True)

        self.draw_canvas = tk.Canvas(
            outer,
            width=cw,
            height=ch,
            bd=0,
            highlightthickness=0,
            bg="black",
            takefocus=True,
        )
        self.draw_canvas.pack(side="left")

        self.side_canvas = tk.Canvas(
            outer, width=SIDEBAR_W, height=ch, bd=0, highlightthickness=0, bg="lightgray"
        )
        self.side_canvas.pack(side="left", fill="y")

        self._cell_rects = {}
        for i in range(W):
            for j in range(H):
                x0, y0 = i * SCALE, j * SCALE
                x1, y1 = x0 + SCALE, y0 + SCALE
                rid = self.draw_canvas.create_rectangle(
                    x0, y0, x1, y1, outline="", fill=self._gray_hex(0.0)
                )
                self._cell_rects[(i, j)] = rid

        self.draw_canvas.bind("<Button-1>", self._on_press_left)
        self.draw_canvas.bind("<ButtonRelease-1>", self._on_release)
        self.draw_canvas.bind("<Button-3>", self._on_press_right)
        self.draw_canvas.bind("<ButtonRelease-3>", self._on_release)
        self.draw_canvas.bind("<B1-Motion>", self._on_motion)
        self.draw_canvas.bind("<B3-Motion>", self._on_motion)
        self.draw_canvas.bind("<Motion>", self._on_motion)
        self.bind("<KeyPress-space>", self._clear)
        self.bind("<Escape>", self._clear)
        self.draw_canvas.bind("<KeyPress-space>", self._clear)
        self.draw_canvas.bind("<Escape>", self._clear)

        self.draw_canvas.bind("<Enter>", lambda e: self.draw_canvas.focus_set())
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._running = True
        self.after(16, self._tick)

    @staticmethod
    def _gray_hex(v: float) -> str:
        c = int(max(0.0, min(1.0, v)) * 255)
        return f"#{c:02x}{c:02x}{c:02x}"

    def _grid_xy(self, event) -> tuple[int, int]:
        mx = min(W - 1, max(0, event.x // SCALE))
        my = min(H - 1, max(0, event.y // SCALE))
        return mx, my

    def _on_press_left(self, event):
        self.mouse_pressed = 1
        self.mx, self.my = self._grid_xy(event)

    def _on_press_right(self, event):
        self.mouse_pressed = 2
        self.mx, self.my = self._grid_xy(event)

    def _on_release(self, event):
        self.mouse_pressed = 0

    def _on_motion(self, event):
        self.mx, self.my = self._grid_xy(event)

    def _clear(self, event=None):
        self.colors.fill(0.0)

    def _on_close(self):
        self._running = False
        self.destroy()

    def _apply_brush(self):
        if self.mouse_pressed == 0:
            return
        mx, my = float(self.mx), float(self.my)
        for i in range(W):
            for j in range(H):
                dist = (i - mx) ** 2 + (j - my) ** 2
                if dist < 1.0:
                    dist = 1.0
                #dist *= dist
                if(dist > 4):
                    continue
                if self.mouse_pressed == 1:
                    self.colors[i, j] += 0.5 / dist
                else:
                    self.colors[i, j] -= 0.5 / dist
        np.clip(self.colors, 0.0, 1.0, out=self.colors)

    def _tick(self):
        if not self._running:
            return
        self._apply_brush()
        inputs = self.colors.reshape((784, 1), order="F")
        out = self.net.feedforward(inputs)
        o = np.asarray(out).flatten()

        for i in range(W):
            for j in range(H):
                v = self.colors[i, j]
                self.draw_canvas.itemconfig(
                    self._cell_rects[(i, j)], fill=self._gray_hex(v)
                )

        self._draw_sidebar(o)
        self.after(1, self._tick)

    def _draw_sidebar(self, outputs: np.ndarray):
        self.side_canvas.delete("all")
        max_digit = int(np.argmax(outputs))
        step = (H * SCALE) // 15
        base_y = 122
        font_label = ("Times", 24, "bold")
        for i in range(10):
            y_bar = base_y + i * step
            y_txt = y_bar + 28
            color = "red" if i == max_digit else "gray"
            self.side_canvas.create_text(
                20, y_txt, text=f"{i}:", font=font_label, fill=color, anchor="w"
            )
            w = max(0, int(float(outputs[i]) * 100))
            g = int(max(0.0, min(1.0, float(outputs[i]))) * 255)
            self.side_canvas.create_rectangle(
                70,
                y_bar,
                70 + w,
                y_bar + 30,
                fill=f"#{0:02x}{g:02x}00",
                outline="",
            )


def _default_mlp_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "trained_net.pkl")


def _default_cnn_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "mnist_cnn.pt")


def main():
    cnn_path = _default_cnn_path()
    mlp_path = _default_mlp_path()

    if os.path.isfile(cnn_path):
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = Net().to(device)
        try:
            state_dict = torch.load(cnn_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(cnn_path, map_location=device)
        model.load_state_dict(state_dict)
        net = CNNAdapter(model, device)
        print(f"Loaded CNN weights from {cnn_path} on {device}.")
    elif os.path.isfile(mlp_path):
        with open(mlp_path, "rb") as f:
            net = pickle.load(f)
        print(f"Loaded mlp network from {mlp_path}.")
    else:
        net = Network([784, 30, 10])
        print(
            "No mnist_cnn.pt or trained_net.pkl found; using a fresh random network "
            "(predictions will be meaningless until you train and save)."
        )
    app = MNISTDigitDrawer(net)
    app.mainloop()


if __name__ == "__main__":
    main()
