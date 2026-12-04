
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

const boardStyle = document.createElement("style");
boardStyle.textContent = `
#sf-board {
  display:grid !important;
  grid-template-columns:repeat(8,minmax(0,1fr));
  gap:0 !important;
  width:min(100%,620px);
  aspect-ratio:1;
  margin:24px auto;
  padding:9px;
  border-radius:17px;
  border:1px solid rgba(116,190,255,.35);
  background:linear-gradient(145deg,#25334d,#101827);
  box-shadow:0 18px 55px rgba(0,0,0,.48),
             0 0 32px rgba(70,160,255,.12);
  overflow:hidden;
}
.sf-square {
  position:relative;
  display:grid;
  place-items:center;
  width:100%;
  min-width:0;
  aspect-ratio:1;
  padding:0;
  border:0;
  border-radius:0;
  cursor:pointer;
  transition:filter .13s, box-shadow .13s;
}
.sf-square:hover { filter:brightness(1.12); }
.sf-light { background:#f0d9b5; }
.sf-dark { background:#b58863; }
.sf-piece {
  font-family:"Segoe UI Symbol","DejaVu Sans",serif;
  font-size:clamp(27px,7vw,58px);
  line-height:1;
  pointer-events:none;
  user-select:none;
}
.sf-white-piece {
  color:#fffdf4;
  text-shadow:0 2px 2px #242424, 0 0 4px #333;
}
.sf-black-piece {
  color:#172033;
  text-shadow:0 1px 1px rgba(255,255,255,.4);
}
.sf-coordinate {
  position:absolute;
  left:4px;
  top:2px;
  font:600 clamp(8px,1.4vw,11px) Inter,sans-serif;
  opacity:.78;
  pointer-events:none;
}
.sf-light .sf-coordinate { color:#9b7654; }
.sf-dark .sf-coordinate { color:#f7e6cc; }
.sf-selected {
  box-shadow:inset 0 0 0 4px #38bdf8;
  z-index:1;
}
.sf-last {
  background-image:linear-gradient(rgba(250,204,21,.38),rgba(250,204,21,.38));
}
.sf-dot {
  position:absolute;
  width:24%;
  height:24%;
  border-radius:50%;
  background:rgba(20,80,45,.55);
  pointer-events:none;
}
.sf-capture {
  position:absolute;
  inset:5%;
  border:4px solid rgba(20,80,45,.55);
  border-radius:50%;
  pointer-events:none;
}
#sf-status {
  text-align:center;
  font-size:14px;
  font-weight:600;
  padding:10px;
  border:1px solid rgba(85,186,255,.2);
  border-radius:10px;
  background:rgba(40,100,190,.09);
}
#sf-best {
  text-align:center;
  overflow-wrap:anywhere;
  margin-top:12px;
}
@media(max-width:600px) {
  #sf-board { padding:5px; border-radius:10px; }
  .sf-selected { box-shadow:inset 0 0 0 3px #38bdf8; }
}
`;
document.head.appendChild(boardStyle);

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
  const ranks = playerSide === "w" ? "87654321" : "12345678";
  const fileOrder = playerSide === "w" ? files : "hgfedcba";

  const history = game.history({ verbose: true });
  const lastMove = history.length ? history[history.length - 1] : null;

  const legalTargets = selected
    ? game.moves({ square: selected, verbose: true }).map(m => m.to)
    : [];

  for (const rank of ranks) {
    for (const file of fileOrder) {
      const square = file + rank;
      const piece = game.get(square);
      const cell = document.createElement("button");

      cell.type = "button";
      cell.className = "sf-square";
      cell.setAttribute("aria-label", square);

      const light = (files.indexOf(file) + Number(rank)) % 2 === 0;
      cell.classList.add(light ? "sf-light" : "sf-dark");

      if (lastMove && (lastMove.from === square || lastMove.to === square)) {
        cell.classList.add("sf-last");
      }

      if (selected === square) {
        cell.classList.add("sf-selected");
      }

      if (piece) {
        const symbol = document.createElement("span");
        symbol.className = "sf-piece " +
          (piece.color === "w" ? "sf-white-piece" : "sf-black-piece");
        symbol.textContent = pieces[piece.color + piece.type];
        cell.appendChild(symbol);
      }

      if ((file === "a") || (rank === (playerSide === "w" ? "1" : "8"))) {
        const coordinate = document.createElement("span");
        coordinate.className = "sf-coordinate";
        coordinate.textContent = file === "a" ? rank : file;
        cell.appendChild(coordinate);
      }

      if (legalTargets.includes(square)) {
        const marker = document.createElement("span");
        marker.className = piece ? "sf-capture" : "sf-dot";
        cell.appendChild(marker);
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
