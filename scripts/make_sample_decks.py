"""Draw the sample decks in ``data/slides/``.

They let a fresh clone run end to end without anyone else's slides in the repo.
Needs reportlab: ``pip install -e ".[dev]"``.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "slides"
WIDTH, HEIGHT = 960, 540

INK, MUTED = HexColor("#1f2430"), HexColor("#6b7280")

# file name -> (accent color, [(title, bullets), ...]); the first slide is the cover
DECKS = {
    "Lecture01-Linear-Regression.pdf": (
        "#257de0",
        [
            ("Linear Regression", ["Fitting a line, and knowing how good the fit is"]),
            (
                "Simple linear regression",
                [
                    "Model: y = beta0 + beta1 * x + noise",
                    "beta0 is the intercept, beta1 is the slope",
                    "Both parameters are estimated from training data",
                ],
            ),
            (
                "Least squares objective",
                [
                    "Choose parameters that minimize the residual sum of squares (RSS)",
                    "RSS = sum over i of (y_i - beta0 - beta1 * x_i)^2",
                    "The loss is convex, so the minimizer is unique when x varies",
                ],
            ),
            (
                "Matrix form",
                [
                    "Stack features into a design matrix A with a column of ones",
                    "Prediction: y_hat = A beta",
                    "Normal equations: beta = (A^T A)^-1 A^T y",
                ],
            ),
            (
                "Evaluating the fit",
                [
                    "Training error measures fit on data used for estimation",
                    "Test error measures generalization to unseen data",
                    "R^2 reports the fraction of variance explained by the model",
                ],
            ),
        ],
    ),
    "Lecture02-Gradient-Descent.pdf": (
        "#f47230",
        [
            ("Gradient Descent", ["Walking downhill when there is no closed form"]),
            (
                "Why iterative optimization",
                [
                    "Closed-form solutions are expensive or unavailable for many models",
                    "Gradient descent only needs the gradient of the loss",
                ],
            ),
            (
                "Update rule",
                [
                    "w_new = w_old - learning_rate * gradient of the loss at w_old",
                    "The learning rate (step size) controls how far each step moves",
                    "Too large a learning rate can diverge; too small converges slowly",
                ],
            ),
            (
                "Stochastic and mini-batch variants",
                [
                    "SGD estimates the gradient from a single sample per step",
                    "Mini-batch gradient descent averages over a small batch",
                    "One epoch is one full pass over the training set",
                ],
            ),
            (
                "Stopping criteria",
                [
                    "Stop when the gradient norm falls below a tolerance",
                    "Or when validation loss stops improving (early stopping)",
                ],
            ),
        ],
    ),
    "Git Internals.pdf": (
        "#008a17",
        [
            ("Git Internals", ["What is actually inside the .git folder"]),
            (
                "Everything is an object",
                [
                    "A blob stores file contents, without the file name",
                    "A tree maps names to blobs and to other trees",
                    "A commit points to one tree and to its parent commits",
                ],
            ),
            (
                "Objects are named by their hash",
                [
                    "The name of an object is the SHA-1 hash of its type, size and content",
                    "Identical files are stored once",
                    "Changing an old commit changes the hash of every commit after it",
                ],
            ),
            (
                "Branches are pointers",
                [
                    "A branch is a small file holding one commit hash",
                    "HEAD usually points to a branch, not to a commit",
                    "Detached HEAD means HEAD holds a commit hash directly",
                ],
            ),
            (
                "Merge or rebase",
                [
                    "A merge commit has two or more parents and keeps history as it happened",
                    "A rebase copies commits onto a new base, so their hashes change",
                    "Avoid rebasing commits that other people have already pulled",
                ],
            ),
            (
                "Getting lost work back",
                [
                    "git reflog lists where HEAD has been, including commits no branch reaches",
                    "Unreachable objects stay on disk until garbage collection removes them",
                ],
            ),
        ],
    ),
}


def draw_deck(path: Path, accent: str, slides: list[tuple[str, list[str]]]) -> None:
    c = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle(slides[0][0])
    c.setAuthor("CiteDeck")

    for number, (title, bullets) in enumerate(slides, start=1):
        if number == 1:
            c.setFillColor(HexColor(accent))
            c.rect(0, 0, WIDTH, HEIGHT, stroke=0, fill=1)
            c.setFillColor(HexColor("#ffffff"))
            c.setFont("Helvetica-Bold", 54)
            c.drawString(72, 280, title)
            c.setFont("Helvetica", 24)
            c.drawString(72, 232, bullets[0])
        else:
            c.setFillColor(HexColor(accent))
            c.rect(0, HEIGHT - 12, WIDTH, 12, stroke=0, fill=1)
            c.setFillColor(INK)
            c.setFont("Helvetica-Bold", 36)
            c.drawString(72, 430, title)
            for row, bullet in enumerate(bullets):
                y = 350 - 62 * row
                c.setFillColor(HexColor(accent))
                c.circle(80, y + 7, 4, stroke=0, fill=1)
                c.setFillColor(INK)
                c.setFont("Helvetica", 22)
                c.drawString(100, y, bullet)
            c.setFillColor(MUTED)
            c.setFont("Helvetica", 14)
            c.drawRightString(WIDTH - 40, 30, str(number))
        c.showPage()
    c.save()


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (accent, slides) in DECKS.items():
        draw_deck(OUT_DIR / name, accent, slides)
        print("wrote", OUT_DIR / name)
