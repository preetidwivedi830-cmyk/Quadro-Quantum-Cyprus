# ============================================================
# ANJAY AI
# Matrix rain + hardcore matrix calculation
# ============================================================

import re
import sys
import time
import random
import threading

import numpy as np

try:
    import pygame
except ImportError:
    pygame = None


# ============================================================
# MATRIX RAIN
# ============================================================

_running = False
_rain_thread = None


def _matrix_rain():
    """Matrix rain animation. Runs only when explicitly triggered."""

    global _running

    if pygame is None:
        print("pygame is not installed.")
        return

    pygame.init()

    WIDTH = 900
    HEIGHT = 600

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("ANJAY AI — MATRIX DECODER")

    clock = pygame.time.Clock()

    # Try several fonts so the animation works on different systems.
    font = None

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for path in font_paths:
        try:
            font = pygame.font.Font(path, 18)
            break
        except Exception:
            pass

    if font is None:
        font = pygame.font.SysFont("monospace", 18)
    #bakwaas turned  off kripya chalte rahe ruke mat
    # Japanese + numbers + English
    characters = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        "アイウエオカキクケコ"
        "サシスセソタチツテト"
        "ナニヌネノハヒフヘホ"
        "マミムメモヤユヨラリルレロ"
        "ワヲン"
        "∑∫√∞≈≠≤≥"
    )

    char_width = 18
    columns = WIDTH // char_width

    # 100 tails as requested
    tail_count = min(100, columns)

    drops = []
    lengths = []

    for i in range(tail_count):
        drops.append(random.randint(-HEIGHT, HEIGHT))
        lengths.append(random.randint(8, 30))

    while _running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                _running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    _running = False

        # translucent black overlay creates the trail effect
        overlay = pygame.Surface((WIDTH, HEIGHT))
        overlay.fill((0, 0, 0))
        overlay.set_alpha(45)
        screen.blit(overlay, (0, 0))

        for i in range(tail_count):

            x = i * char_width
            y = drops[i]

            for j in range(lengths[i]):

                char = random.choice(characters)

                yy = y - j * 18

                if yy < 0 or yy >= HEIGHT:
                    continue

                # Bright head
                if j == 0:
                    color = (220, 255, 220)
                else:
                    brightness = max(50, 220 - j * 7)
                    color = (0, brightness, 0)

                text = font.render(char, True, color)
                screen.blit(text, (x, yy))

            drops[i] += 5

            if drops[i] - lengths[i] * 18 > HEIGHT:

                drops[i] = random.randint(-500, -20)
                lengths[i] = random.randint(8, 30)

        # Outer box
        pygame.draw.rect(
            screen,
            (0, 180, 0),
            (10, 10, WIDTH - 20, HEIGHT - 20),
            2
        )

        # Header
        header_font = pygame.font.SysFont("monospace", 24, bold=True)

        title = header_font.render(
            "ANJAY AI  //  MATRIX DECODER",
            True,
            (120, 255, 120)
        )

        screen.blit(title, (30, 25))

        pygame.display.flip()

        clock.tick(30)

    pygame.quit()


def start_matrix_rain():
    """Start rain in background."""

    global _running, _rain_thread

    if _running:
        return

    _running = True

    _rain_thread = threading.Thread(
        target=_matrix_rain,
        daemon=True
    )

    _rain_thread.start()


def stop_matrix_rain():

    global _running

    _running = False

    if _rain_thread is not None:
        _rain_thread.join(timeout=2)


# ============================================================
# MATRIX PARSER
# ============================================================

def parse_matrix(text):

    if text is None:
        return None

    text = str(text).strip()

    # Remove the word "matrix"
    text = re.sub(
        r"\bmatrix\b",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    # --------------------------------------------------------
    # Format:
    # [[2 1 3] [1 4 2] [3 2 1]]
    # --------------------------------------------------------

    rows = re.findall(
        r"\[([^\[\]]+)\]",
        text
    )

    if rows:

        matrix_rows = []

        for row in rows:

            numbers = re.findall(
                r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
                row
            )

            if not numbers:
                continue

            matrix_rows.append(
                [float(x) for x in numbers]
            )

        if matrix_rows:

            width = len(matrix_rows[0])

            if any(len(r) != width for r in matrix_rows):
                raise ValueError(
                    "All matrix rows must have the same number of elements."
                )

            return np.array(
                matrix_rows,
                dtype=float
            )

    # --------------------------------------------------------
    # Format:
    # [2 1 3] [1 4 2] [3 2 1]
    # --------------------------------------------------------

    rows = re.findall(
        r"\[([^\]]+)\]",
        text
    )

    if rows:

        matrix_rows = []

        for row in rows:

            numbers = re.findall(
                r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
                row
            )

            if numbers:
                matrix_rows.append(
                    [float(x) for x in numbers]
                )

        if matrix_rows:

            width = len(matrix_rows[0])

            if any(len(r) != width for r in matrix_rows):
                raise ValueError(
                    "Invalid matrix: rows have different lengths."
                )

            return np.array(
                matrix_rows,
                dtype=float
            )

    # --------------------------------------------------------
    # Try Python-style:
    #
    # [[2,1,3],[1,4,2],[3,2,1]]
    # --------------------------------------------------------

    if "[" in text and "]" in text:

        numbers = re.findall(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
            text
        )

        if numbers:

            count = len(numbers)

            size = int(round(count ** 0.5))

            if size * size == count:

                values = [
                    float(x)
                    for x in numbers
                ]

                return np.array(
                    values,
                    dtype=float
                ).reshape(size, size)

    return None


# ============================================================
# MATRIX DISPLAY
# ============================================================

def print_matrix(matrix, title=None):

    if title:
        print(f"\n## {title}\n")

    for row in matrix:

        print(
            "[ "
            + "  ".join(
                f"{x:10.5g}"
                for x in row
            )
            + " ]"
        )


# ============================================================
# HARDCORE MATRIX CALCULATION
# ============================================================

def hardcore_matrix_calculation(matrix):

    A = np.array(matrix, dtype=float)

    rows, cols = A.shape

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║             HARDCORE MATRIX ENGINE              ║")
    print("╚══════════════════════════════════════════════════╝")

    print()
    print(f"Dimensions : {rows} x {cols}")

    print("\n## INPUT MATRIX")
    print_matrix(A)

    # --------------------------------------------------------
    # Rank
    # --------------------------------------------------------

    print("\n[ BASIC ANALYSIS ]")

    rank = np.linalg.matrix_rank(A)

    print("Rank:")
    print(rank)

    # --------------------------------------------------------
    # Transpose
    # --------------------------------------------------------

    transpose = A.T

    print("\nTranspose:")
    print_matrix(transpose, "Aᵀ")

    # --------------------------------------------------------
    # Multiplication
    # --------------------------------------------------------

    if rows == cols:

        square = A @ A

        print("\n[ MATRIX MULTIPLICATION ]")
        print_matrix(square, "A²")

        # ----------------------------------------------------
        # Determinant
        # ----------------------------------------------------

        determinant = np.linalg.det(A)

        print("\n[ SQUARE MATRIX ANALYSIS ]")

        print(
            "Determinant:",
            determinant
        )

        # ----------------------------------------------------
        # Trace
        # ----------------------------------------------------

        trace = np.trace(A)

        print(
            "Trace:",
            trace
        )

        # ----------------------------------------------------
        # Eigenvalues / vectors
        # ----------------------------------------------------

        try:

            eigenvalues, eigenvectors = np.linalg.eig(A)

            print("\nEigenvalues:")

            for i, value in enumerate(
                eigenvalues,
                start=1
            ):

                print(
                    f"λ{i} = {value}"
                )

            print("\nEigenvectors:")
            print(eigenvectors)

        except Exception as e:

            print(
                "Eigenvalue calculation error:",
                e
            )

        # ----------------------------------------------------
        # Inverse
        # ----------------------------------------------------

        if abs(determinant) > 1e-12:

            try:

                inverse = np.linalg.inv(A)

                print("\nInverse:")
                print_matrix(
                    inverse,
                    "A⁻¹"
                )

                # Adjugate
                adjugate = inverse * determinant

                print("\nAdjugate:")
                print(adjugate)

            except Exception as e:

                print(
                    "Inverse calculation error:",
                    e
                )

        else:

            print(
                "\nInverse:"
            )

            print(
                "Matrix is singular; inverse does not exist."
            )

        # ----------------------------------------------------
        # Characteristic polynomial
        # ----------------------------------------------------

        try:

            characteristic = np.poly(A)

            print(
                "\nCharacteristic polynomial:"
            )

            print(characteristic)

        except Exception as e:

            print(
                "Characteristic polynomial error:",
                e
            )

        # ----------------------------------------------------
        # SVD
        # ----------------------------------------------------

        try:

            print(
                "\nSingular Value Decomposition:"
            )

            U, singular_values, VT = np.linalg.svd(A)

            print("\nU:")
            print(U)

            print("\nSingular values:")
            print(singular_values)

            print("\nVᵀ:")
            print(VT)

        except Exception as e:

            print(
                "SVD error:",
                e
            )

        # ----------------------------------------------------
        # Condition number
        # ----------------------------------------------------

        try:

            condition = np.linalg.cond(A)

            print(
                "\nCondition number:"
            )

            print(condition)

        except Exception as e:

            print(
                "Condition number error:",
                e
            )

    # --------------------------------------------------------
    # Frobenius norm
    # --------------------------------------------------------

    frobenius = np.linalg.norm(A, "fro")

    print(
        "\nFrobenius norm:"
    )

    print(frobenius)

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║                 DECODING COMPLETE               ║")
    print("╚══════════════════════════════════════════════════╝")

    return A


# ============================================================
# MAIN ANJAY FUNCTION
# ============================================================

def matrix_decode_animation(matrix_text=None):

    """
    Main function for Anjay.

    Example:

        matrix_decode_animation(
            "matrix [[2 1 3] [1 4 2] [3 2 1]]"
        )
    """

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║              ANJAY AI MATRIX DECODER            ║")
    print("╚══════════════════════════════════════════════════╝")

    print()
    print("Initializing matrix decoder...")

    # --------------------------------------------------------
    # Parse FIRST.
    # This prevents the animation from being interrupted by
    # a matrix parsing error.
    # --------------------------------------------------------

    try:

        matrix = parse_matrix(matrix_text)

    except Exception as e:

        print(
            "\nMatrix parsing error:",
            e
        )

        return None

    if matrix is None:

        print("\nNo matrix supplied.")

        return None

    # --------------------------------------------------------
    # Matrix successfully detected
    # --------------------------------------------------------

    print("\n## MATRIX DETECTED")

    print("\nStarting Matrix animation...")

    # Start rain ONLY after a valid matrix is detected.
    start_matrix_rain()

    # Give the window a moment to appear.
    time.sleep(1.5)

    print("\nAnimation running...")
    print("Starting hardcore matrix calculation...")

    # --------------------------------------------------------
    # Calculation happens while rain continues.
    # --------------------------------------------------------

    try:

        result = hardcore_matrix_calculation(
            matrix
        )

    finally:

        # Stop animation after calculation
        stop_matrix_rain()

    return result


# ============================================================
# ANJAY COMPATIBILITY ALIAS
# ============================================================

def run_matrix(matrix_text=None):

    return matrix_decode_animation(
        matrix_text
    )


# ============================================================
# IMPORTANT:
#
# DO NOT PUT ANY CODE HERE THAT AUTOMATICALLY RUNS THE MATRIX.
#
# matrix.py is intentionally passive when imported.
# ============================================================

if __name__ == "__main__":

    # Only runs if you execute:
    #
    # python matrix.py
    #
    # It does NOT run when Anjay imports matrix.py.

    matrix_decode_animation(
        "matrix [[2 1 3] [1 4 2] [3 2 1]]"
    )
