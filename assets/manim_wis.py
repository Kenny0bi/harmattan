"""The weighted interval score, built up from one real forecast.

Every number here is taken from a forecast this repository actually made:
Oregon, reference date 2026-01-24, one week ahead, from the sealed 2025-26
holdout. Observed 432 admissions against a predicted median of 206. The score
assembled on screen, 123.34, is what `harmattan.scoring.wis` returns for it.

Render (Manim CE lives only in the ember venv on this machine, and needs
TinyTeX on PATH for real LaTeX):

  PATH="$HOME/Library/TinyTeX/bin/universal-darwin:/usr/local/bin:$PATH" \\
  ../ember/.venv/bin/manim -qh assets/manim_wis.py WeightedIntervalScore
"""

import numpy as np
from manim import *

# The 23 required quantile levels, and the forecast that was actually made.
LEVELS = np.array([0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
                   0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
                   0.85, 0.90, 0.95, 0.975, 0.99])
Q = np.array([51.4, 75.8, 88.7, 104.0, 115.9, 130.3, 146.8, 157.7, 165.5,
              177.1, 187.8, 206.1, 227.6, 247.2, 272.3, 285.3, 317.6, 334.6,
              362.2, 477.0, 609.7, 660.9, 870.3])
Y = 432.0

NIGHT = "#141B2E"
BONE = "#E8E2D4"
DUST = "#F2C14E"
DUST_D = "#A66F2E"
CYAN = "#5BD1D7"
ROSE = "#E9556E"
VIOLET = "#9B8CE0"
DIM = "#9AA0B4"


class WeightedIntervalScore(Scene):
    def construct(self):
        self.camera.background_color = NIGHT

        title = Text("How a probabilistic forecast is scored",
                     font_size=40, color=BONE)
        sub = Text("Oregon, one week ahead, 24 January 2026",
                   font_size=22, color=DIM).next_to(title, DOWN, buff=0.28)
        self.play(FadeIn(title, shift=UP * 0.3), run_time=1.2)
        self.play(FadeIn(sub), run_time=0.6)
        self.wait(1.0)
        self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

        # ---------------------------------------------------------- the fan
        ax = Axes(x_range=[0, 1, 1], y_range=[0, 900, 200],
                  x_length=6.4, y_length=5.6,
                  axis_config={"color": DIM, "stroke_width": 2,
                               "include_ticks": False, "include_tip": False},
                  y_axis_config={"include_ticks": True,
                                 "numbers_to_include": [0, 200, 400, 600, 800],
                                 "font_size": 20})
        ax.to_edge(LEFT, buff=1.0).shift(DOWN * 0.15)
        ylab = Text("weekly flu hospital admissions", font_size=19, color=DIM)
        ylab.rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.42)
        self.play(Create(ax), FadeIn(ylab), run_time=1.2)

        def yp(v):
            return ax.c2p(0, v)[1]

        xL, xR = ax.c2p(0.16, 0)[0], ax.c2p(0.84, 0)[0]

        # 11 nested central intervals, palest outside
        bands = VGroup()
        for k in range(11):
            lo, hi = Q[k], Q[22 - k]
            band = Rectangle(width=xR - xL, height=yp(hi) - yp(lo),
                             stroke_width=0,
                             fill_color=DUST, fill_opacity=0.10)
            band.move_to([(xL + xR) / 2, (yp(hi) + yp(lo)) / 2, 0])
            bands.add(band)
        med = Line([xL, yp(Q[11]), 0], [xR, yp(Q[11]), 0],
                   color=DUST, stroke_width=4)
        # Inside the plot, not to the right of it: the right margin is where
        # the interval braces go later and they collide there.
        medlab = Text("median 206", font_size=20, color=DUST)
        medlab.next_to(med, UP, buff=0.10).align_to(med, LEFT).shift(RIGHT * 0.18)

        cap = Text("the forecast: 23 quantiles,\nnested into 11 intervals",
                   font_size=21, color=BONE, line_spacing=0.8)
        cap.to_edge(RIGHT, buff=0.7).shift(UP * 2.2)

        self.play(LaggedStart(*[FadeIn(b) for b in bands], lag_ratio=0.08),
                  run_time=2.0)
        self.play(Create(med), FadeIn(medlab), FadeIn(cap), run_time=1.0)
        self.wait(0.9)

        # ------------------------------------------------------ the outcome
        obs = DashedLine([xL - 0.4, yp(Y), 0], [xR + 1.6, yp(Y), 0],
                         color=CYAN, stroke_width=4, dash_length=0.13)
        dot = Dot([xR + 1.6, yp(Y), 0], color=CYAN, radius=0.09)
        obslab = Text("what happened: 432", font_size=21, color=CYAN)
        obslab.next_to(dot, RIGHT, buff=0.2)
        self.play(FadeOut(cap), run_time=0.4)
        self.play(Create(obs), FadeIn(dot), FadeIn(obslab), run_time=1.1)
        self.wait(0.8)

        # -------------------------------------------- one interval, up close
        k50 = 6                      # the 50% interval: levels 0.25 and 0.75
        lo, hi = Q[k50], Q[22 - k50]
        box = Rectangle(width=xR - xL, height=yp(hi) - yp(lo),
                        stroke_color=BONE, stroke_width=3,
                        fill_color=DUST, fill_opacity=0.22)
        box.move_to([(xL + xR) / 2, (yp(hi) + yp(lo)) / 2, 0])
        boxlab = Text("the 50% interval", font_size=21, color=BONE)
        boxlab.to_edge(RIGHT, buff=0.7).shift(UP * 2.4)
        self.play(FadeIn(box), FadeIn(boxlab), run_time=0.9)

        # The brace goes on the right: on the left margin it lands on top of
        # the axis title and the 200 tick.
        width = BraceBetweenPoints([xR + 0.28, yp(lo), 0],
                                   [xR + 0.28, yp(hi), 0], direction=RIGHT,
                                   color=DUST)
        wlab = MathTex(r"u-\ell = 171", font_size=28, color=DUST)
        wlab.next_to(width, RIGHT, buff=0.12)
        self.play(GrowFromCenter(width), Write(wlab), run_time=1.0)

        miss = BraceBetweenPoints([xR + 1.95, yp(hi), 0],
                                  [xR + 1.95, yp(Y), 0], direction=RIGHT,
                                  color=ROSE)
        mlab = MathTex(r"y-u = 114", font_size=28, color=ROSE)
        mlab.next_to(miss, RIGHT, buff=0.12)
        self.play(GrowFromCenter(miss), Write(mlab), run_time=1.0)
        self.wait(0.6)

        formula = MathTex(
            r"\mathrm{IS}_\alpha=", r"(u-\ell)", r"+",
            r"\tfrac{2}{\alpha}(\ell-y)\mathbf{1}\{y<\ell\}", r"+",
            r"\tfrac{2}{\alpha}(y-u)\mathbf{1}\{y>u\}",
            font_size=30)
        formula[1].set_color(DUST)
        formula[3].set_color(VIOLET)
        formula[5].set_color(ROSE)
        formula.to_edge(DOWN, buff=0.55)
        self.play(Write(formula), run_time=2.0)
        self.wait(0.8)

        worked = MathTex(r"171+\tfrac{2}{0.5}(114)=628",
                         font_size=32, color=BONE)
        worked.next_to(boxlab, DOWN, buff=0.4)
        self.play(Write(worked), run_time=1.3)
        self.wait(1.0)

        note = Text("the penalty scales by 2/α,\n"
                    "so a narrow interval only\n"
                    "pays if you are right",
                    font_size=19, color=DIM, line_spacing=0.85)
        note.next_to(worked, DOWN, buff=0.42)
        self.play(FadeIn(note), run_time=0.9)
        self.wait(1.6)

        self.play(FadeOut(box), FadeOut(width), FadeOut(wlab), FadeOut(miss),
                  FadeOut(mlab), FadeOut(worked), FadeOut(note),
                  FadeOut(boxlab), FadeOut(formula), run_time=0.8)

        # ------------------------------------------------- all the intervals
        head = Text("every interval scored, then weighted by α/2",
                    font_size=22, color=BONE)
        head.to_edge(RIGHT, buff=0.7).shift(UP * 2.4)
        self.play(FadeIn(head), run_time=0.6)

        flashes = VGroup()
        for k in range(11):
            lo_k, hi_k = Q[k], Q[22 - k]
            r = Rectangle(width=xR - xL, height=max(yp(hi_k) - yp(lo_k), 0.02),
                          stroke_color=BONE, stroke_width=2.4,
                          fill_opacity=0.0)
            r.move_to([(xL + xR) / 2, (yp(hi_k) + yp(lo_k)) / 2, 0])
            flashes.add(r)
        self.play(LaggedStart(*[Create(r) for r in flashes], lag_ratio=0.18),
                  run_time=2.4)
        self.play(FadeOut(flashes), run_time=0.5)

        wis_eq = MathTex(
            r"\mathrm{WIS}=\frac{1}{K+\tfrac12}\left[\tfrac12|y-m|"
            r"+\sum_{k=1}^{K}\tfrac{\alpha_k}{2}\,\mathrm{IS}_{\alpha_k}\right]",
            font_size=34)
        wis_eq.to_edge(DOWN, buff=0.75)
        self.play(Write(wis_eq), run_time=2.4)
        self.wait(1.0)

        total = MathTex(r"\mathrm{WIS}=123.34", font_size=40, color=CYAN)
        total.next_to(head, DOWN, buff=0.55)
        self.play(Write(total), run_time=1.2)

        split = VGroup(
            MathTex(r"28.55", font_size=30, color=DUST),
            Text("paid for width", font_size=20, color=BONE),
            MathTex(r"94.79", font_size=30, color=VIOLET),
            Text("paid for being too low", font_size=20, color=BONE),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.34, 0.26), col_alignments="rl")
        split.next_to(total, DOWN, buff=0.5)
        self.play(FadeIn(split), run_time=1.0)
        self.wait(1.8)

        # ------------------------------------------------- the other identity
        self.play(FadeOut(split), FadeOut(total), FadeOut(head),
                  FadeOut(obslab), FadeOut(medlab), run_time=0.7)
        self.play(FadeOut(wis_eq), run_time=0.5)

        same = Text("the same number, a shorter way",
                    font_size=24, color=BONE).to_edge(RIGHT, buff=0.7).shift(UP * 2.2)
        pin = MathTex(
            r"\mathrm{WIS}=\frac{2}{K}\sum_{\tau}"
            r"\big[\tau-\mathbf{1}\{y<q_\tau\}\big]\,(y-q_\tau)",
            font_size=32)
        pin.to_edge(DOWN, buff=0.9)
        self.play(FadeIn(same), Write(pin), run_time=2.2)
        self.wait(1.2)

        check = Text("both definitions implemented, agree to 1e-9\n"
                     "over 200 random forecasts, in the tests",
                     font_size=19, color=DIM, line_spacing=0.85)
        check.next_to(same, DOWN, buff=0.5)
        self.play(FadeIn(check), run_time=0.9)
        self.wait(2.0)

        self.play(FadeOut(pin), FadeOut(check), FadeOut(same), FadeOut(ylab),
                  FadeOut(ax), FadeOut(bands), FadeOut(med), FadeOut(obs),
                  FadeOut(dot), run_time=1.0)

        end = Text("harmattan", font_size=44, color=DUST)
        end2 = Text("scoring the CDC FluSight hub from the definitions up",
                    font_size=22, color=DIM).next_to(end, DOWN, buff=0.32)
        self.play(FadeIn(end, shift=UP * 0.2), FadeIn(end2), run_time=1.2)
        self.wait(1.6)
