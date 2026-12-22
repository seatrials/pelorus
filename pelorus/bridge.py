"""The bridge display for people: the view on top, the chart and the instruments below."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .chart import INK, MAGENTA, draw_large

W, VIEW_H, CHART = 1024, 256, 640
PAPER, BRASS, TRACK = (244, 240, 230), (150, 115, 50), (215, 60, 30)


class Bridge:
    def __init__(self, env):
        self.env = env
        self._chart = self._window = None

    def new_chart(self):
        self._chart = None

    def draw(self, truth=False):
        """The display as [H, W, 3] uint8. `truth` adds the real track, for everyone but the navigator."""
        env = self.env
        if self._chart is None:
            self._chart = draw_large(env.world, env.passage, CHART, env.charted_departure, env.arrival_radius)
        page = Image.new("RGB", (W, VIEW_H + CHART), PAPER)
        page.paste(Image.fromarray(env.look(env.boat.heading + env.pelorus, (VIEW_H, W))), (0, 0))
        chart = self._chart.copy()
        if truth:
            k = CHART / env.world.size
            pts = [(x * k, CHART - y * k) for x, y in env.track]
            d = ImageDraw.Draw(chart)
            if len(pts) > 1:
                d.line(pts, fill=TRACK, width=2)
            (x, y), a = pts[-1], env.boat.heading
            d.polygon([(x + r * np.sin(a + q), y - r * np.cos(a + q)) for r, q in ((11, 0), (8, 2.5), (8, -2.5))],
                      fill=TRACK, outline=INK)
        page.paste(chart, (0, VIEW_H))
        d = ImageDraw.Draw(page)
        big, small = ImageFont.load_default(30), ImageFont.load_default(15)

        d.line([W / 2, 0, W / 2, 12], fill=(255, 255, 255), width=2)            # the sighting vane
        rel = np.degrees(env.pelorus)
        side = "ahead" if abs(rel) < 0.5 else f"{abs(rel):.0f}° to {'starboard' if rel > 0 else 'port'}"
        d.text((W / 2 + 8, 2), side, fill=(255, 255, 255), font=small, stroke_width=1, stroke_fill=INK)

        if truth:
            d.text((CHART + 14, VIEW_H + 8), env.weather.describe(), fill=TRACK, font=ImageFont.load_default(12))
        cx, cy, r = CHART + (W - CHART) / 2, VIEW_H + 195, 130
        self._card(d, cx, cy, r, env.compass, env.pelorus, small)
        d.text((cx, cy + r + 28), f"{np.degrees(env.compass) % 360:03.0f}° compass", fill=INK, font=big, anchor="mm")
        s = env.stopwatch
        d.text((cx, cy + r + 90), f"{int(s // 60):02d}:{int(s % 60):02d}", fill=INK, font=ImageFont.load_default(48),
               anchor="mm")
        d.text((cx, cy + r + 124), "stopwatch", fill=BRASS, font=small, anchor="mm")
        x0, y = CHART + 60, VIEW_H + CHART - 110
        x1 = W - 60
        for label, value in (("throttle", env.boat.throttle), ("wheel", (env.boat.wheel + 1) / 2)):
            d.text((x0, y - 18), label, fill=BRASS, font=small)
            d.line([x0, y + 8, x1, y + 8], fill=INK, width=2)
            x = x0 + (x1 - x0) * value
            d.ellipse([x - 7, y + 1, x + 7, y + 15], fill=BRASS, outline=INK)
            y += 55
        return np.asarray(page)

    @staticmethod
    def _card(d, cx, cy, r, compass, pelorus, font):
        """A compass card under a fixed lubber line, with the pelorus vane laid across it."""
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(252, 252, 248), outline=INK, width=2)
        for deg in range(0, 360, 10):
            a = np.radians(deg) - compass
            q = r * (0.86 if deg % 30 == 0 else 0.93)
            d.line([cx + q * np.sin(a), cy - q * np.cos(a), cx + r * np.sin(a), cy - r * np.cos(a)], fill=INK)
            if deg % 30 == 0:
                name = {0: "N", 90: "E", 180: "S", 270: "W"}.get(deg, str(deg))
                d.text((cx + 0.74 * r * np.sin(a), cy - 0.74 * r * np.cos(a)), name, fill=INK, font=font, anchor="mm")
        d.line([cx, cy - r - 12, cx, cy - 0.9 * r], fill=TRACK, width=4)
        s, c = np.sin(pelorus), np.cos(pelorus)
        d.line([cx - 0.6 * r * s, cy + 0.6 * r * c, cx + 0.6 * r * s, cy - 0.6 * r * c], fill=MAGENTA, width=2)
        d.ellipse([cx + 0.6 * r * s - 4, cy - 0.6 * r * c - 4, cx + 0.6 * r * s + 4, cy - 0.6 * r * c + 4], fill=MAGENTA)

    def show(self, frame, fps):
        try:
            import pygame
        except ImportError as e:
            raise ImportError("render_mode='human' needs pygame: pip install 'pelorus[play]'") from e
        if self._window is None:
            pygame.display.init()
            self._window = pygame.display.set_mode((frame.shape[1], frame.shape[0]))
            pygame.display.set_caption("pelorus")
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        self._window.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        self._clock.tick(fps)

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
            self._window = None
