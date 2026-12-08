"""Generate the small, original sample decks shipped in ``data/slides/``.

The decks exist only so that a fresh clone can run ``make index && make serve``
end to end. Regenerate with ``python scripts/make_sample_deck.py``
(requires ``reportlab``, included in the ``dev`` extra).
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "slides"

DECKS: dict[str, list[tuple[str, list[str]]]] = {
    "Lecture01-Linear-Regression.pdf": [
        (
            "Lecture 1: Linear Regression",
            ["CiteDeck sample deck", "Original teaching material written for this repository"],
        ),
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
    "Lecture02-Gradient-Descent.pdf": [
        (
            "Lecture 2: Gradient Descent",
            ["CiteDeck sample deck", "Original teaching material written for this repository"],
        ),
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
}


def render_deck(path: Path, slides: list[tuple[str, list[str]]]) -> None:
    width, height = landscape(letter)
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1)
    c.setTitle(path.stem.replace("-", " "))
    c.setAuthor("CiteDeck sample")
    for title, bullets in slides:
        c.setFont("Helvetica-Bold", 30)
        c.drawString(60, height - 90, title)
        c.setFont("Helvetica", 20)
        y = height - 160
        for bullet in bullets:
            c.drawString(80, y, f"- {bullet}")
            y -= 42
        c.showPage()
    c.save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, slides in DECKS.items():
        out = OUT_DIR / name
        render_deck(out, slides)
        print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
