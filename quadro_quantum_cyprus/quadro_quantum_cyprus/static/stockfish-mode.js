import { Chess } from "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm";

const game = new Chess();
const board = document.getElementById("sf-board");
const status = document.getElementById("sf-status");
const best = document.getElementById("sf-best");
const sideSelect = document.getElementById("sf-side");

const pieces = {
  wk:"♔", wq:"♕", wr:"♖", wb:"♗", wn:"♘", wp:"♙",
  bk:"♚", bq:"♛", br:"♜", bb:"♝", bn:"♞", bp:"♟"
};

let selected = null;
let worker = null;
let engineReady = false;
let playerSide = "w";
let waiting = false;

function send(command) {
  if (worker) worker.postMessage(command);
}

function startEngine() {
  if (worker) return;

  status.textContent = "Starting Stockfish 19 Lite…";
  worker = new Worker("/api/stockfish/stockfish-19-lite-single.js");

  worker.onmessage = event => {
    const line = String(event.data);

    if (line === "uciok") send("isready");

    if (line === "readyok") {
      engineReady = true;
      status.textContent = "Stockfish 19 Lite ready";
      if (game.turn() !== playerSide) computerMove();
    }

    if (line.startsWith("info") && line.includes(" pv ")) {
      const pv = line.split(" pv ")[1];
      if (pv) best.textContent = "Analysis: " + pv;
    }

    if (line.startsWith("bestmove")) {
      const move = line.split(" ")[1];

      if (move && move !== "(none)" && waiting) {
        game.move({
          from: move.slice(0, 2),
          to: move.slice(2, 4),
          promotion: move[4] || "q"
        });
      }

      waiting = false;
      render();
    }
  };

  worker.onerror = () => {
    status.textContent = "Engine failed to load. Refresh the page and try again.";
  };

  send("uci");
}

function computerMove() {
  if (!engineReady || waiting || game.isGameOver()) return;

  waiting = true;
  status.textContent = "Stockfish is thinking…";
  send("position fen " + game.fen());
  send("go depth 12");
}

function render() {
  board.innerHTML = "";
  const files = "abcdefgh";
  const ranks = playerSide === "w"
    ? "87654321"
    : "12345678";

  for (const rank of ranks) {
    const fileOrder = playerSide === "w"
      ? files
      : "hgfedcba";

    for (const file of fileOrder) {
      const square = file + rank;
      const piece = game.get(square);
      const cell = document.createElement("button");

      cell.type = "button";
      cell.textContent = piece
        ? pieces[piece.color + piece.type]
        : "";

      const light = (files.indexOf(file) + Number(rank)) % 2 === 0;
      cell.style.cssText = `
        aspect-ratio:1;
        border:0;
        border-radius:3px;
        font-size:clamp(22px,5vw,40px);
        cursor:pointer;
        background:${light ? "#e5e7eb" : "#64748b"};
        color:${piece?.color === "b" ? "#111827" : "#ffffff"};
      `;

      if (selected === square) {
        cell.style.outline = "3px solid #38bdf8";
      }

      cell.onclick = () => selectSquare(square);
      board.appendChild(cell);
    }
  }

  if (game.isCheckmate()) {
    status.textContent = "Checkmate!";
  } else if (game.isDraw()) {
    status.textContent = "Draw!";
  } else if (game.isCheck()) {
    status.textContent = "Check!";
  } else if (!waiting) {
    status.textContent =
      game.turn() === playerSide ? "Your turn" : "Stockfish's turn";
  }
}

function selectSquare(square) {
  if (waiting || game.turn() !== playerSide || game.isGameOver()) return;

  const piece = game.get(square);

  if (!selected) {
    if (piece && piece.color === playerSide) {
      selected = square;
      render();
    }
    return;
  }

  if (piece && piece.color === playerSide) {
    selected = square;
    render();
    return;
  }

  try {
    const move = game.move({
      from: selected,
      to: square,
      promotion: "q"
    });

    if (move) {
      selected = null;
      render();
      computerMove();
      return;
    }
  } catch (_) {}

  selected = null;
  render();
}

document.getElementById("sf-new").onclick = () => {
  game.reset();
  selected = null;
  waiting = false;
  send("stop");
  render();

  if (playerSide === "b") computerMove();
};

document.getElementById("sf-undo").onclick = () => {
  if (waiting) {
    send("stop");
    waiting = false;
  }

  game.undo();
  game.undo();
  selected = null;
  render();
};

sideSelect.onchange = () => {
  playerSide = sideSelect.value;
  game.reset();
  selected = null;
  waiting = false;
  send("stop");
  render();

  if (playerSide === "b") computerMove();
};

render();
startEngine();
