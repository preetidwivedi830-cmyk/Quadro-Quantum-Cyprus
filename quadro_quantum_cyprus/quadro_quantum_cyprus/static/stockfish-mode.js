import { Chess } from "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm";

const $ = id => document.getElementById(id);
const game = new Chess();
const board = $("sf-board"), status = $("sf-status"), best = $("sf-best");
const side = $("sf-side"), mode = $("sf-mode");
const levels = {
  beginner: { skill: 0, time: 150 }, easy: { skill: 3, time: 250 },
  medium: { skill: 8, time: 500 }, hard: { skill: 14, time: 900 },
  expert: { skill: 20, time: 1500 }
};
const pieces = { wk:"♔", wq:"♕", wr:"♖", wb:"♗", wn:"♘", wp:"♙",
                 bk:"♚", bq:"♛", br:"♜", bb:"♝", bn:"♞", bp:"♟" };
let selected = null, worker = null, ready = false, waiting = false;
const style = document.createElement("style");
style.textContent = `
#sf-board{position:relative;display:grid!important;grid-template-columns:repeat(8,minmax(0,1fr));
 gap:0!important;width:min(100%,620px);max-width:620px!important;aspect-ratio:1;
 padding:0;border:5px solid #263950;border-radius:12px;overflow:hidden;
 margin:22px auto;box-shadow:0 15px 45px #0006}
.sf-square{position:relative;display:grid;place-items:center;width:100%;min-width:0;
 aspect-ratio:1;border:0;border-radius:0;padding:0;cursor:pointer}
.sf-light{background:#e8d7b8}.sf-dark{background:#668673}
.sf-piece{font:clamp(24px,6vw,56px)/1 "Segoe UI Symbol","DejaVu Sans",serif;
 pointer-events:none;user-select:none;z-index:1}
.sf-white{color:#fff9e9;text-shadow:0 2px 2px #243044,0 0 2px #243044}
.sf-black{color:#172333;text-shadow:0 1px 2px #fff8}
.sf-coordinate{position:absolute;bottom:2px;left:3px;font:600 clamp(8px,1.4vw,11px)/1 sans-serif;
 color:#263849;pointer-events:none}
.sf-selected{box-shadow:inset 0 0 0 4px #37c9ff}
.sf-last{background-image:linear-gradient(#f7cf414f,#f7cf414f)}
.sf-check{background-image:radial-gradient(ellipse,#ff384bc9,#ff384b25)}
.sf-mate{background-image:radial-gradient(ellipse,#f10d36,#a9003477)}
.sf-target{position:absolute;width:25%;height:25%;border-radius:50%;background:#173d3680;pointer-events:none}
.sf-capture{position:absolute;inset:4%;border:4px solid #173d3680;border-radius:50%;pointer-events:none}
.sf-arrows{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:3}
#sf-status{text-align:center;padding:12px;border:1px solid #55baff44;border-radius:10px;font-weight:600}
#sf-result:not([hidden]){padding:16px;margin:12px 0;border:1px solid #ff657a88;
 border-radius:12px;background:#a9263833;text-align:center}
#sf-result-title{font-size:1.35rem;color:#ffadb5}
#sf-result-text{margin:5px 0 12px}
#sf-best{text-align:center;overflow-wrap:anywhere}
#stockfish select,#stockfish button:not(.sf-square){border-radius:9px}
`;
document.head.appendChild(style);

function send(command) { if (worker) worker.postMessage(command); }
function startEngine() {
  if (mode.value === "local") return;
  status.textContent = "Starting Stockfish…";
  const current = new Worker("/api/stockfish/stockfish-19-lite-single.js");
  worker = current;
  current.onmessage = event => {
    if (worker !== current) return;
    const line = String(event.data);
    if (line === "uciok") {
      send("setoption name Skill Level value " + levels[mode.value].skill);
      send("isready");
    } else if (line === "readyok") {
      ready = true;
      render();
      computerMove();
    } else if (line.startsWith("info") && line.includes(" pv ")) {
      best.textContent = "Analysis · " + line.split(" pv ")[1];
    } else if (line.startsWith("bestmove")) {
      const move = line.split(" ")[1];
      if (waiting && move && move !== "(none)" && !game.isGameOver()) {
        try { game.move({from:move.slice(0,2), to:move.slice(2,4), promotion:move[4] || "q"}); }
        catch (_) { best.textContent = "Engine returned an invalid move."; }
      }
      waiting = false;
      render();
    }
  };
  current.onerror = () => {
    if (worker !== current) return;
    ready = false; waiting = false;
    status.textContent = "Engine could not load. Try a new game or local two-player mode.";
  };
  send("uci");
}
function computerMove() {
  if (!ready || waiting || mode.value === "local" || game.isGameOver() || game.turn() === side.value) return;
  waiting = true;
  status.textContent = "Stockfish is thinking…";
  send("position fen " + game.fen());
  send("go movetime " + levels[mode.value].time);
}
function kingSquare() {
  for (const row of game.board()) for (const p of row)
    if (p && p.type === "k" && p.color === game.turn()) return p.square;
  return null;
}
function center(square) {
  const f = "abcdefgh".indexOf(square[0]), r = Number(square[1]) - 1;
  return side.value === "w" ? [f + .5, 7 - r + .5] : [7 - f + .5, r + .5];
}
function drawCheckArrows(king) {
  if (!king) return;
  const attackers = typeof game.attackers === "function" ? game.attackers(king, game.turn() === "w" ? "b" : "w") : [];
  if (!attackers.length) return;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 8 8");
  svg.setAttribute("class", "sf-arrows");
  svg.setAttribute("aria-hidden", "true");
  const defs = document.createElementNS(ns, "defs");
  const marker = document.createElementNS(ns, "marker");
  marker.setAttribute("id", "sf-arrow-head");
  marker.setAttribute("markerWidth", "3"); marker.setAttribute("markerHeight", "3");
  marker.setAttribute("refX", "2.5"); marker.setAttribute("refY", "1.5");
  marker.setAttribute("orient", "auto"); marker.setAttribute("markerUnits", "strokeWidth");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M0 0 L3 1.5 L0 3 Z"); path.setAttribute("fill", "#ff394d");
  marker.append(path); defs.append(marker); svg.append(defs);
  const [x2,y2] = center(king);
  for (const from of attackers) {
    const [x1,y1] = center(from);
    const line = document.createElementNS(ns, "line");
    for (const [key,value] of Object.entries({x1,y1,x2,y2,stroke:"#ff394d","stroke-width":".12",
      "stroke-linecap":"round","marker-end":"url(#sf-arrow-head)",opacity:".88"}))
      line.setAttribute(key, value);
    svg.append(line);
  }
  board.append(svg);
}
function render() {
  board.replaceChildren();
  const files = side.value === "w" ? "abcdefgh" : "hgfedcba";
  const ranks = side.value === "w" ? "87654321" : "12345678";
  const history = game.history({verbose:true}), last = history[history.length - 1];
  const targets = selected ? game.moves({square:selected, verbose:true}).map(m => m.to) : [];
  const king = game.isCheck() ? kingSquare() : null;
  for (const rank of ranks) for (const file of files) {
    const square = file + rank, piece = game.get(square);
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "sf-square " + (("abcdefgh".indexOf(file) + Number(rank)) % 2 === 0 ? "sf-light" : "sf-dark");
    cell.setAttribute("aria-label", square + (piece ? " " + (piece.color === "w" ? "white " : "black ") + piece.type : ""));
    if (last && (last.from === square || last.to === square)) cell.classList.add("sf-last");
    if (selected === square) cell.classList.add("sf-selected");
    if (king === square) cell.classList.add(game.isCheckmate() ? "sf-mate" : "sf-check");
    if (piece) {
      const p = document.createElement("span");
      p.className = "sf-piece " + (piece.color === "w" ? "sf-white" : "sf-black");
      p.textContent = pieces[piece.color + piece.type]; cell.append(p);
    }
    if (file === files[0] || rank === ranks[7]) {
      const c = document.createElement("span"); c.className = "sf-coordinate";
      c.textContent = file === files[0] ? rank : file; cell.append(c);
    }
    if (targets.includes(square)) {
      const dot = document.createElement("span"); dot.className = piece ? "sf-capture" : "sf-target"; cell.append(dot);
    }
    cell.onclick = () => selectSquare(square); board.append(cell);
  }
  drawCheckArrows(king);
  const result = $("sf-result");
  result.hidden = !game.isGameOver();
  if (game.isCheckmate()) {
    const loser = game.turn() === "w" ? "White" : "Black";
    const playerLost = mode.value !== "local" && game.turn() === side.value;
    $("sf-result-title").textContent = playerLost ? "You are checkmated!" : loser + " is checkmated!";
    $("sf-result-text").textContent = (loser === "White" ? "Black" : "White") +
      " wins. Red arrows show the attacking pieces. Choose another mode or start a new game.";
    status.textContent = "Checkmate · Game over";
  } else if (game.isDraw()) {
    $("sf-result-title").textContent = "Draw";
    $("sf-result-text").textContent = "The game is over. Start a new game or change mode.";
    status.textContent = "Draw · Game over";
  } else if (!waiting) {
    const turn = game.turn() === "w" ? "White" : "Black";
    status.textContent = (game.isCheck() ? "Check! · " : "") +
      (mode.value === "local" ? turn + " to move" : game.turn() === side.value ? "Your turn" : ready ? "Stockfish's turn" : "Starting Stockfish…");
  }
}
function selectSquare(square) {
  if (waiting || game.isGameOver() || (mode.value !== "local" && game.turn() !== side.value)) return;
  const piece = game.get(square);
  if (piece && piece.color === game.turn()) {
    selected = selected === square ? null : square; render(); return;
  }
  if (!selected) return;
  try {
    game.move({from:selected, to:square, promotion:"q"});
    selected = null; render(); computerMove(); return;
  } catch (_) { selected = null; render(); }
}
function reset() {
  if (worker) worker.terminate();
  worker = null; ready = false; waiting = false; selected = null;
  game.reset(); best.textContent = "Analysis will appear during engine play.";
  side.disabled = mode.value === "local";
  render(); startEngine();
}
$("sf-new").onclick = reset;
$("sf-undo").onclick = () => {
  if (waiting) return;
  if (!game.undo()) return;
  if (mode.value !== "local" && game.turn() !== side.value) game.undo();
  selected = null; render(); computerMove();
};
mode.onchange = reset;
side.onchange = reset;
$("sf-change").onclick = () => { mode.focus(); };
reset();
