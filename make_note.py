"""Rebuild the research note with ReportLab 4.4.9 after python certify.py."""
import csv
import os
from pathlib import Path
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "output/pdf/stopped-pass-at-k.pdf"
DEST.parent.mkdir(parents=True, exist_ok=True)
fonts = Path(reportlab.__file__).parent / "fonts"
for face, file in [("V", "Vera"), ("VB", "VeraBd"), ("VI", "VeraIt"), ("VBI", "VeraBI")]:
    pdfmetrics.registerFont(TTFont(face, str(fonts / (file + ".ttf"))))
pdfmetrics.registerFontFamily("V", normal="V", bold="VB", italic="VI", boldItalic="VBI")
ink, grey, teal, warm, rule, mint, cream = map(HexColor, (
    "#132D39", "#465F69", "#006E65", "#AA421E", "#CEDBD8", "#C0E6DD", "#F0F6F5"))
W, H, X, R = 612, 792, 48, 564
width = R-X
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797033600")
c = Canvas(str(DEST), pagesize=(W, H), invariant=True)
c.setAuthor("PassK Pilot")
c.setCreator("PassK Pilot / make_note.py")
c.setTitle("Estimating pass@k with a third of the generations")
c.setSubject("A retrospective evaluation of stopped sampling with finite-bank error bounds")


def rows(file):
    with (ROOT / "results" / file).open() as f:
        return list(csv.DictReader(f))


def txt(x, y, s, size=10, font="V", color=ink, align="left"):
    c.setFont(font, size)
    c.setFillColor(color)
    length = pdfmetrics.stringWidth(s, font, size)
    start = x - length * {"left": 0, "right": 1, "center": .5}[align]
    assert start >= 25 and start + length <= W-25, (s, start, length)
    c.drawString(start, H-y, s)


def rect(x, y, w, h, color):
    c.setFillColor(color)
    c.rect(x, H-y-h, w, h, fill=1, stroke=0)


def line(x, y, x2, y2, color=rule, weight=.7):
    c.setStrokeColor(color)
    c.setLineWidth(weight)
    c.line(x, H-y, x2, H-y2)


def para(y, content, x=X, w=width, size=10.4, lead=15.3, color=ink, end=735):
    p = Paragraph(content, ParagraphStyle("body", fontName="V", fontSize=size,
                  leading=lead, textColor=color, splitLongWords=False, spaceAfter=0))
    _, h = p.wrap(w, 800)
    if y+h > end + .05:
        print("Check text", content[:37], y+h, "limit", end)
    p.drawOn(c, x, H-y-h)
    return y+h


def head(page, category):
    txt(X, 38, "PASS@K   /   RESEARCH NOTE", 8.4, "VB", teal)
    txt(R, 38, category.upper(), 8.4, "VB", grey, "right")
    line(X, 50, R, 50, ink)
    line(X, 747, R, 747)
    txt(X, 765, "DECEMBER 2026     /     RETROSPECTIVE STUDY", 8, "V", grey)
    txt(R, 765, f"{page}   /   4", 8, "VB", teal, "right")


def title(y, s):
    txt(X, y, s, min(28, width / pdfmetrics.stringWidth(s, "Times-Bold", 1)), "Times-Bold")


def sub(y, s):
    txt(X, y, s, 13, "VB", teal)


def formula(y, s):
    rect(X, y, width, 32, cream)
    txt(X+13, y+20, s, 11, "VB", teal)


def table(y, cols, cells, highlight=-1):
    for i, data in enumerate(cells):
        if i == highlight:
            rect(X, y-14, width, 21, cream)
        for j, (x, s) in enumerate(zip(cols, data)):
            txt(x, y, s, 8.4 if not i else 9.6, "VB" if i in [0, highlight] else "V",
                grey if not i else (teal if i == highlight else ink),
                "right" if j else "left")
        line(X, y+7, R, y+7)
        y += 21


def gap_plot():
    data = rows("certificates.csv")[17:61]
    x = lambda k: 82 + (k - 18) * 476 / 43
    y = lambda value: 483 - 44 * value
    txt(X, 371, "DeepScaleR minus distilled model, percentage points", 9.2, "VB", ink)
    for tick in (-1, 0, 1, 2):
        line(82, y(tick), 558, y(tick))
        txt(69, y(tick)+3, str(tick), 8.2, "V", grey, "right")
    def curve(key, values, p, start=False):
        for i, item in enumerate(values):
            method = p.moveTo if start and i == 0 else p.lineTo
            method(x(int(item["k"])), H - y(float(item[key])))
    p = c.beginPath()
    curve("archive_low_pp", data, p, True)
    curve("archive_high_pp", reversed(data), p)
    p.close()
    c.setFillColor(mint)
    c.drawPath(p, fill=1, stroke=0)
    line(82, y(0), 558, y(0), grey, .85)
    p = c.beginPath()
    curve("archive_full_pp", data, p, True)
    c.setStrokeColor(teal)
    c.setLineWidth(2.1)
    c.drawPath(p)
    for k in (18, 22, 30, 40, 50, 61):
        txt(x(k), 561, str(k), 8.6, "VB" if k == 30 else "V",
            warm if k == 30 else grey, "center")
    c.setDash(2, 2)
    line(x(30), 419, x(30), 547, warm, 1)
    c.setDash()
    txt(x(30)+9, 426, "From k = 30, every ordering", 9.2, "VB", warm)
    txt(x(30)+9, 439, "gives a negative gap.", 9.2, "VB", warm)
    txt(558, 575, "Budget k", 8.4, "V", grey, "right")
    line(X, 583, X+19, 583, teal, 2)
    txt(X+25, 586, "Full gap", 8.8, "V", grey)
    rect(140, 578, 17, 9, mint)
    txt(163, 586, "All possible stopped gaps at fixed counts", 8.8, "V", grey)


head(1, "Evidence")
title(88, "Estimating pass@k with a third")
title(120, "of the generations")
para(139, "How much sampling does it take to recover a model comparison? On 1,060 matched math problems, stopping each model at its 12th verified success or 128 attempts cuts the expected answer count by <b>67.04%</b>. With uniformly shuffled answers, the estimator is unbiased at every budget from 1 to 128.", size=11.2, lead=16.5, end=210)
line(X, 210, R, 210)
for x, value, label in [(X, "271,360", "Full generations"), (218, "89,430", "Expected generations"), (402, "68 of 68", "Directions preserved")]:
    txt(x, 244, value, 22, "VB", teal)
    txt(x, 262, label, 9.1, "V", grey)
line(X, 277, R, 277)
para(291, "At each budget from 61 through 128, the paired gap can move by <b>less than 0.060 percentage points</b> for any possible answers or ordering. With these archived totals fixed, the maximum drops below <b>0.001663 points</b>. The full gap in that range is -1.98 to -1.24 points.", end=356)
gap_plot()
sub(621, "What the comparison establishes")
para(635, 'The original <link color="#006E65" href="https://github.com/cafferychen777/passk-inference/tree/main/examples/deepscaler32k">DeepScaleR evaluation</link> supplied success counts for DeepSeek-R1-Distill-Qwen-1.5B and DeepScaleR-1.5B-Preview. Its reported loss region motivated the choice of k = 61 to 128. The wider sign result starting at 30 is exploratory. The band shows possible orderings. It cannot establish significance. New generations can change the counts, and GPU time was never measured.', end=733)
c.showPage()

head(2, "Estimator and error")
title(90, "Why the last success matters")
para(108, "Pass@k measures success at least once in k tries. Take a fixed bank of n binary grades with C successes. Let q(n, C, k) be the chance a uniformly chosen k-subset misses all successes. Using choose(a, b) for a binomial coefficient, the conventional score is", end=166)
formula(170, "U = 1 - q(n, C, k) = 1 - choose(n - C, k) / choose(n, k)")
sub(233, "One stopped prefix gives the whole curve")
para(247, "Set a hit threshold r in advance. If the bank ends with fewer than r hits, use U. Otherwise the r-th success occurs at T, possibly on the final attempt. That last observation is a known hit. Score the first T - 1 positions with r - 1 hits for all smaller budgets.", end=301)
formula(306, "G = 1 - q(T - 1, r - 1, k)   for k < T,      G = 1   for k ≥ T")
txt(X, 366, "Example     /     12th success at attempt 20", 9.5, "VB", grey)
for i, value in enumerate([1,0,1,1,0,1,0,1,1,0,1,1,0,1,0,1,1,0,0,1]):
    x = X + i*26
    rect(x, 378, 20, 16, (warm if i == 19 else teal) if value else rule)
    txt(x+10, 389.6, str(value), 8.2, "VB", HexColor("#FFFFFF") if value else ink, "center")
txt(X, 412, "11 hits among the first 19     /     corrected pass@1 = 11/19", 9, "V", grey)
txt(R, 412, "Known hit", 9, "VB", warm, "right")
para(430, "Under uniform ordering given C, the event of a hit in the first k trials has mean U. Given a threshold hit at T, the first T - 1 positions contain a uniformly located set of r - 1 successes. Averaging the event over those arrangements gives G. Averaging again over terminal states recovers U for every C and k. Feedback between attempts can invalidate this step.", end=510)
sub(537, "A sharp guarantee for any order")
para(551, "A hit at T leaves the full count between r and r + n - T. Write f(T) for the stopped miss score, taking it as zero for k ≥ T. The error G - U equals q(n, C, k) - f(T), decreasing with C. Its largest positive value A occurs with r initial hits and all failures afterward. To maximize the opposite error B, fill the unseen suffix with hits.", end=633)
formula(638, "A = q(n, r, k)      B = max over T of [ f(T) - q(n, r + n - T, k) ]")
para(684, "The two sides can err in opposite directions, so the sharp paired bound is A + B. At k = 61 the two extremes occur at (T, C) = (12, 12) and (126, 14). They sum to 0.0597498 points. All later budgets have smaller bounds. From 117 through 128 the score is exact.", size=9.6, lead=13.6, end=737)
c.showPage()

head(3, "Expected cost")
title(90, "How much cheaper could a rule be?")
para(108, "Consider rules that use only one question’s binary prefix. Each must stay within 0.05 percentage points of the full score on <b>every question</b> for k = 61 to 128, whatever the unseen answers. A rule promising accuracy only for a benchmark mean has more freedom.", end=172)
sub(193, "1    Count the prefixes that force another draw")
para(207, "After t draws and j hits, the total could be anywhere from j to j + n - t. At any budget, the two extreme totals give an interval of possible full scores. If one interval is wider than twice the tolerance e, the rule must continue. Otherwise it can return all interval midpoints. This is the earliest possible stop if bias is allowed.", end=285)
sub(307, "2    Require unbiased scores in [0, 1] for every total")
para(321, "Let a be the fraction already stopped among paths with j hits by time t. Given j, these prefixes are uniform under every feasible total c. A rule using only the prefix and private randomness therefore has the same a for all those totals. Let p(c) be the chance of reaching this count at time t in a full random ordering.", end=394)
para(400, "On each such stopped path, completing with failures forces its reported failure score at 61 to be at least d = q(n, j, 61) - e. Elsewhere that score is nonnegative. Its required mean gives a constraint for each total whenever d is positive.", end=459)
formula(466, "q(n, c, 61) ≥ d × p(c) × a       for every feasible c")
para(509, "Use the tightest resulting upper bound on a, capped at 1, and set a to zero where the width test forces continuation. Sum the remaining probability of continuing over all prefix lengths, then add across the 2,120 banks. This gives a lower bound on expected draws.", end=567)
table(586, [X+5, 438, R-5], [
    ("Rule or comparison class", "Expected draws", "Excess cost¹"),
    ("Midpoint optimum, bias allowed", "86,517.83", "3.36545%"),
    ("Bounded unbiased lower bound", "89,117.72", "≤ 0.3500%"),
    ("12-hit estimator", "89,429.55", "Reference")], 3)
para(672, "¹ Excess of the 12-hit rule relative to the listed comparator, computed before rounding. The 0.35% guarantee depends on these archived counts. For any one count, the ratio to the bounded unbiased lower bound is at most 1.084834. A lower bound need not be attainable.", size=9.3, lead=13.6, color=grey, end=735)
c.showPage()

head(4, "Practical limits")
title(90, "How batching and answer length affect cost")
para(108, "At C ≥ r the mean draw count is r(n + 1)/(C + 1) by symmetry of the gaps between successes. Harder prompts with fewer than r hits require all n attempts. Batch generation must charge every answer in the final batch, even after the stopping hit.", end=168)
sub(189, "Expected generations on the paired evaluation")
batches = rows("batches.csv")
for i, v in enumerate([batches[j] for j in [0, 2, 4, 5, 7]]):
    y = 215 + 23*i
    x, w = 154, 292
    used, fraction = float(v["expected_generations"]), 1 - float(v["fraction_saved"])
    txt(X, y+4, "Batch " + v["batch"], 9.6, "V")
    rect(x, y-6, w, 11, cream)
    rect(x, y-6, w*fraction, 11, teal if not i else grey)
    txt(R, y+4, f"{used:,.0f}   ({fraction:.1%})", 9.3, "VB" if not i else "V", ink, "right")
para(327, "With single draws and independent uniform shuffles of the archived banks, the probability of exceeding one third of the full count is below 1.55 in a billion. This bound uses the exact hitting-time distributions. Batch size 4 already exceeds a third in expectation.", size=9.7, lead=14.3, end=381)
sub(406, "Output tokens on three separate MATH-500 panels")
tab = [("Qwen2.5 checkpoint", "Full tokens", "Draws saved", "Tokens saved")]
for row in rows("token_costs.csv"):
    if row["batch"] == "1":
        tab.append((row["panel"].split("Qwen2.5-")[1], f'{int(row["full_output_tokens"]):,}',
                    f'{float(row["fraction_draws_saved"]):.2%}', f'{float(row["fraction_tokens_saved"]):.2%}'))
table(434, [X+5, 338, 444, R-5], tab)
para(522, "Each panel contains 200 problems with 64 attempts. Here the rule stops at 10 hits. These expectations use recorded output lengths and grades shuffled together. The paired DeepScaleR files lack lengths. Neither comparison measures wall time, input tokens or verifier costs.", size=9.7, lead=14.3, end=586)
sub(609, "Reproduction and related work")
para(623, 'Run <b>python certify.py</b> for the exact calculations. The full proofs are in Theory.md. For a prospective trial, fix the grid and threshold first, then record tokens, utilization, verification latency and elapsed time against a complete reference run.', size=9.6, lead=13.8, end=675)
para(684, '<link color="#006E65" href="https://arxiv.org/abs/2609.22547">Yang et al. (paired data)</link>   /   <link color="#006E65" href="https://github.com/nepersoned/priors-not-policies">Bae (token data)</link>   /   <link color="#006E65" href="https://arxiv.org/abs/2107.03374">Chen et al. (pass@k)</link>   /   <link color="#006E65" href="https://doi.org/10.1214/aoms/1177706361">DeGroot (sequential estimation)</link><br/><link color="#006E65" href="https://arxiv.org/abs/2510.05197">Kazdan et al. (prediction)</link>   /   <link color="#006E65" href="https://arxiv.org/abs/2612.08876">Zhang et al. (adaptive estimation)</link>   /   <link color="#006E65" href="https://doi.org/10.1214/aoms/1177731018">Girshick et al. (sampling plans)</link>', size=8.6, lead=14, color=grey, end=734)
c.showPage()
c.save()
