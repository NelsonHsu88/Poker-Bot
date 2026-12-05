const RANKS = "AKQJT98765432";
const SUITS = "shdc";
const SUIT_SYMBOL = { s: "\u2660", h: "\u2665", d: "\u2666", c: "\u2663" };
const ACTION_WORD = { fold: "folds", check: "checks", call: "calls", bet: "bets", raise: "raises" };
const ACTION_WORD_YOU = { fold: "fold", check: "check", call: "call", bet: "bet", raise: "raise" };

const state = {
  mode: "analyze",
  bots: [],
  analyze: {
    seats: [
      { cards: ["Ah", "Kh"], folded: false, bet: 0 },
      { cards: [null, null], folded: false, bet: 1 },
      { cards: [null, null], folded: false, bet: 1 },
      { cards: [null, null], folded: true, bet: 0 },
      { cards: [null, null], folded: true, bet: 0 },
    ],
    hero: 0,
    button: 0,
    board: ["Qh", "7h", "2c", null, null],
    potBefore: 3,
    bigBlind: 1,
    bets: "auto",
    initiative: false,
    iterations: 100000,
    style: "balanced",
    result: null,
    loading: false,
    error: null,
  },
  sim: {
    seats: ["pro", "evolved", "tag", "maniac", "station"],
    hands: 20000,
    result: null,
    replay: null,
    step: 0,
    loading: null,
    error: null,
    timer: null,
  },
  play: {
    seats: ["you", "pro", "evolved", "tag", "maniac"],
    game: null,
    hint: true,
    loading: false,
    error: null,
  },
};

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const num = (x, d = 2) => (Math.round(x * 10 ** d) / 10 ** d).toString();
const signed = (x, d = 1) => (x > 0 ? "+" : "") + x.toFixed(d);

async function api(path, body, method = "POST") {
  const res = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : "Request failed");
  }
  return data;
}

function cardFace(code) {
  const r = code[0] === "T" ? "10" : code[0];
  return '<span class="r">' + r + '</span><span class="s">' + SUIT_SYMBOL[code[1]] + "</span>";
}

function cardHTML(code, { small = false, cls = "" } = {}) {
  const size = small ? " sm" : "";
  if (code === "back") return '<div class="card back' + size + " " + cls + '"></div>';
  if (!code) return '<div class="card slot' + size + " " + cls + '"></div>';
  return '<div class="card suit-' + code[1] + size + " " + cls + '">' + cardFace(code) + "</div>";
}

function cardButton(code, attrs, small = true) {
  const size = small ? " sm" : "";
  if (!code) return '<button class="card slot' + size + '" ' + attrs + ' title="Choose a card">+</button>';
  return '<button class="card suit-' + code[1] + size + '" ' + attrs + ' title="Change card">' + cardFace(code) + "</button>";
}

function positionLabel(offset, n) {
  if (offset === 0) return "BTN";
  if (offset === 1) return "SB";
  if (offset === 2) return "BB";
  if (offset === n - 1) return "CO";
  return offset === 3 ? "UTG" : "UTG+" + (offset - 3);
}

function seatPositions(n, bottom) {
  return Array.from({ length: n }, (_, i) => {
    const k = (i - bottom + n) % n;
    const a = Math.PI / 2 + (k * 2 * Math.PI) / n;
    return { x: 50 + 44 * Math.cos(a), y: 50 + 41 * Math.sin(a) };
  });
}

function botName(name) {
  return name === "you" ? "You" : name;
}

function botOptions(selected, allowYou) {
  const opts = state.bots.map((b) => '<option value="' + b.name + '" ' + (b.name === selected ? "selected" : "") + ">" + botName(b.name) + "</option>");
  if (allowYou) opts.unshift('<option value="you" ' + (selected === "you" ? "selected" : "") + ">You</option>");
  return opts.join("");
}

/* ---------- bets and chips ---------- */

function analyzeSpot(a) {
  const filled = a.board.filter(Boolean).length;
  const street = filled >= 5 ? 3 : filled === 4 ? 2 : filled >= 3 ? 1 : 0;
  const bb = +a.bigBlind > 0 ? +a.bigBlind : 1;
  const betSize = bb * (street >= 2 ? 2 : 1);
  const bets = a.seats.map((s) => Math.max(0, +s.bet || 0));
  const inBets = bets.reduce((x, y) => x + y, 0);
  const maxBet = Math.max(0, ...bets);
  const heroBet = bets[a.hero] || 0;
  const raw = Math.round(maxBet / (street === 0 ? bb : betSize));
  return {
    street, betSize, bets, inBets, maxBet, heroBet,
    pot: Math.max(0, +a.potBefore || 0) + inBets,
    toCall: Math.max(0, maxBet - heroBet),
    autoBets: street === 0 ? Math.min(4, Math.max(1, raw)) : Math.min(4, Math.max(0, raw)),
  };
}

function facingText(street, bets, toCall) {
  if (toCall <= 0) return bets === 0 || (street === 0 && bets === 1) ? "Nobody has bet; you can check or bet" : "You have matched the bet";
  const names = street === 0 ? ["", "the big blind", "a raise", "a 3-bet", "a 4-bet (capped)"] : ["", "a bet", "a raise", "a 3-bet", "a 4-bet (capped)"];
  return "Facing " + names[Math.min(4, Math.max(1, bets))];
}

function potLabel(spot) {
  return "Pot " + num(spot.pot) + (spot.toCall > 0 ? "  \u00b7  to call " + num(spot.toCall) : "");
}

function spotLine(a, spot) {
  const bets = a.bets === "auto" ? spot.autoBets : +a.bets;
  return "<div><b>Pot " + num(spot.pot) + "</b> = " + num(Math.max(0, +a.potBefore || 0)) + " from earlier streets + " + num(spot.inBets) + " bet this street</div>" +
    "<div>Your bet <b>" + num(spot.heroBet) + "</b> \u00b7 biggest bet <b>" + num(spot.maxBet) + "</b> \u00b7 to call <b>" + num(spot.toCall) + "</b></div>" +
    "<div>" + esc(facingText(spot.street, bets, spot.toCall)) + "</div>";
}

function chipSpot(p) {
  return { x: 50 + (p.x - 50) * 0.58, y: 50 + (p.y - 50) * 0.5 };
}

function chipsHTML(bets, pos, editable, hidden) {
  return bets.map((b, i) => {
    const c = chipSpot(pos[i]);
    const style = ' style="left:' + c.x + "%;top:" + c.y + '%"';
    if (editable && !(hidden && hidden[i] && !(b > 0))) {
      return '<label class="bet-chip edit' + (b > 0 ? "" : " zero") + '"' + style + ' title="Bet this street, in big blinds"><i></i>' +
        '<input type="number" min="0" step="any" inputmode="decimal" data-bet="' + i + '" aria-label="Bet of seat ' + (i + 1) + '" value="' + (b > 0 ? num(b) : "") + '" placeholder="bet"></label>';
    }
    return b > 0 ? '<div class="bet-chip"' + style + "><i></i>" + num(b) + "</div>" : "";
  }).join("");
}

function refreshAnalyzeLive() {
  const a = state.analyze;
  const spot = analyzeSpot(a);
  a.result = null;
  const res = $("#analyze-result");
  if (res) res.innerHTML = "";
  document.querySelectorAll(".eq-badge").forEach((el) => el.remove());
  $("#pot").textContent = potLabel(spot);
  const line = $("#spot-line");
  if (line) line.innerHTML = spotLine(a, spot);
  document.querySelectorAll(".bet-chip.edit input").forEach((el) => el.parentElement.classList.toggle("zero", !(spot.bets[+el.dataset.bet] > 0)));
}

function removeAnalyzeSeat(i) {
  const a = state.analyze;
  if (a.seats.length <= 2 || i === a.hero) return;
  a.seats.splice(i, 1);
  if (a.hero > i) a.hero -= 1;
  if (a.button > i) a.button -= 1;
  a.button = Math.min(a.button, a.seats.length - 1);
  a.result = null;
}

/* ---------- table state from hand events (replay and play) ---------- */

function tableFromEvents(events, n) {
  const t = {
    holes: Array(n).fill(null), board: [], pot: 0, folded: Array(n).fill(false), last: Array(n).fill(null),
    button: null, winners: [], net: null, strengths: {}, acting: null, bets: Array(n).fill(0),
  };
  for (const e of events) {
    if (e.type === "deal") { t.holes = e.holes.slice(); t.button = e.button; }
    else if (e.type === "blind") { t.pot = e.pot; t.bets[e.seat] = e.amount; t.last[e.seat] = { text: e.amount === 0.5 ? "SB 0.5" : "BB 1", kind: "check" }; }
    else if (e.type === "street") { t.board = e.board; t.pot = e.pot; t.bets = Array(n).fill(0); t.last = t.last.map((l, i) => (t.folded[i] ? l : null)); }
    else if (e.type === "action") {
      t.pot = e.pot;
      t.bets[e.seat] = e.to;
      if (e.action === "fold") t.folded[e.seat] = true;
      t.last[e.seat] = { text: e.action + (e.action === "raise" ? " to " + num(e.to) : e.amount ? " " + num(e.amount) : ""), kind: e.action };
      t.acting = e.seat;
    } else if (e.type === "showdown") {
      t.board = e.board;
      for (const [s, h] of Object.entries(e.hands)) t.holes[s] = h;
      t.strengths = e.strengths;
    } else if (e.type === "result") { t.net = e.net; t.winners = e.winners; t.acting = null; t.bets = Array(n).fill(0); }
  }
  return t;
}

/* ---------- table rendering ---------- */

function analyzeSeat(s, i, a, n, pos, eqBySeat) {
  const hero = i === a.hero;
  const label = positionLabel((i - a.button + n) % n, n);
  const eq = eqBySeat[i] !== undefined ? '<span class="eq-badge">' + pct(eqBySeat[i]) + "</span>" : "";
  const me = hero ? '<span class="chip-btn on">You</span>' : '<button class="chip-btn" data-hero="' + i + '" title="Make this your seat">Sit here</button>';
  const fold = hero ? "" : '<button class="chip-btn ' + (s.folded ? "" : "on") + '" data-fold="' + i + '" title="Toggle whether this player is still in the hand">' + (s.folded ? "Folded" : "In hand") + "</button>";
  return '<div class="seat ' + (hero ? "hero " : "") + (s.folded ? "folded" : "") + '" style="left:' + pos.x + "%;top:" + pos.y + '%">' +
    '<div class="seat-head"><span class="seat-name">' + (hero ? "You" : "Player " + (i + 1)) + '</span><span class="seat-pos">' + label + '</span><span class="grow"></span>' + eq +
    '<button class="dealer ' + (i === a.button ? "on" : "") + '" data-dealer="' + i + '" title="Move the dealer button here">D</button>' +
    (hero || n <= 2 ? "" : '<button class="seat-x" data-remove="' + i + '" title="Remove this player">&times;</button>') + "</div>" +
    '<div class="seat-cards">' + cardButton(s.cards[0], 'data-pick="seat:' + i + ':0"') + cardButton(s.cards[1], 'data-pick="seat:' + i + ':1"') + "</div>" +
    '<div class="seat-foot">' + me + fold + "</div></div>";
}

function renderTable() {
  const seatsEl = $("#seats");
  const boardEl = $("#board");
  const potEl = $("#pot");
  const hint = $("#table-hint");
  let html = "";
  let chips = "";
  if (state.mode === "analyze") {
    const a = state.analyze;
    const n = a.seats.length;
    const pos = seatPositions(n, a.hero);
    const eqBySeat = {};
    if (a.result) for (const p of a.result.players) eqBySeat[p.seat] = p.equity;
    const spot = analyzeSpot(a);
    a.seats.forEach((s, i) => { html += analyzeSeat(s, i, a, n, pos[i], eqBySeat); });
    chips = chipsHTML(spot.bets, pos, true, a.seats.map((x) => x.folded));
    boardEl.innerHTML = a.board.map((c, i) => cardButton(c, 'data-pick="board:' + i + '"', false)).join("");
    potEl.textContent = potLabel(spot);
    hint.textContent = "Click a card slot to choose cards, and a chip to set that player's bet this street.";
  } else {
    const isSim = state.mode === "simulate";
    const names = isSim ? state.sim.seats : state.play.game ? state.play.game.seats : state.play.seats;
    const n = names.length;
    let t = null;
    if (isSim && state.sim.replay) t = tableFromEvents(state.sim.replay.events.slice(0, state.sim.step + 1), n);
    if (!isSim && state.play.game && state.play.game.events.length) t = tableFromEvents(state.play.game.events, n);
    const bottom = isSim ? 0 : Math.max(0, names.indexOf("you"));
    const pos = seatPositions(n, bottom);
    const game = !isSim ? state.play.game : null;
    const locked = (isSim && state.sim.replay) || (game && !game.done) || state.play.loading && !isSim;
    const minSeats = 3;
    names.forEach((name, i) => {
      const hero = name === "you";
      let cards;
      if (t) {
        const holes = t.holes[i];
        const win = t.net && t.winners.includes(i) ? "win" : "";
        cards = holes ? holes.map((c) => cardHTML(c, { small: true, cls: win })).join("") : cardHTML("back", { small: true }) + cardHTML("back", { small: true });
      } else cards = cardHTML(null, { small: true }) + cardHTML(null, { small: true });
      const last = t && t.last[i];
      const total = !isSim && state.play.game ? state.play.game.totals[i] : null;
      const netHand = t && t.net ? t.net[i] : null;
      const label = t && t.button !== null ? positionLabel((i - t.button + n) % n, n) : "";
      const acting = (!isSim && state.play.game && state.play.game.decision && hero) || (isSim && t && t.acting === i);
      const cls = ["seat", hero ? "hero" : "", t && t.folded[i] ? "folded" : "", t && t.net && t.winners.includes(i) ? "winner" : "", acting ? "acting" : ""].join(" ");
      const fixed = locked || (game && hero);
      const head = fixed ? '<span class="seat-name">' + esc(botName(name)) + "</span>" : '<select data-bot="' + i + '">' + botOptions(name, !isSim && !game) + "</select>";
      const remove = !locked && !hero && n > minSeats ? '<button class="seat-x" data-remove="' + i + '" title="Remove this player">&times;</button>' : "";
      let foot = last ? '<span class="bubble ' + last.kind + '">' + esc(last.text) + "</span>" : "<span></span>";
      if (t && t.strengths[i]) foot += '<span class="seat-pos">' + esc(t.strengths[i]) + "</span>";
      if (netHand !== null) foot += '<span class="net ' + (netHand > 0 ? "pos" : netHand < 0 ? "neg" : "") + '">' + signed(netHand) + "</span>";
      else if (total !== null) foot += '<span class="net ' + (total > 0 ? "pos" : total < 0 ? "neg" : "") + '">' + signed(total) + " bb</span>";
      html += '<div class="' + cls + '" style="left:' + pos[i].x + "%;top:" + pos[i].y + '%">' +
        '<div class="seat-head">' + head + '<span class="seat-pos">' + label + '</span><span class="grow"></span>' + (t && t.button === i ? '<span class="dealer on">D</span>' : "") + remove + "</div>" +
        '<div class="seat-cards">' + cards + '</div><div class="seat-foot">' + foot + "</div></div>";
    });
    const board = t ? t.board : [];
    if (t) chips = chipsHTML(t.bets, pos, false);
    boardEl.innerHTML = Array.from({ length: 5 }, (_, i) => cardHTML(board[i] || null)).join("");
    const dec = game && game.decision;
    potEl.textContent = t ? "Pot " + num(t.pot) + " bb" + (dec && dec.to_call > 0 ? "  \u00b7  you call " + num(dec.to_call) : "") : "";
    hint.textContent = isSim ? "Pick a bot for every seat. Stakes are 0.5/1 fixed-limit, measured in big blinds."
      : !game ? "Set one seat to You and pick bots for the rest."
      : game.done ? "Between hands you can add, remove or swap players." : "Chips show what each player has bet this street.";
  }
  seatsEl.innerHTML = html;
  $("#chips").innerHTML = chips;
  const pg = state.play.game;
  const canEdit = state.mode === "analyze" || (state.mode === "simulate" && !state.sim.replay) || (state.mode === "play" && (!pg || pg.done) && !state.play.loading);
  const count = state.mode === "analyze" ? state.analyze.seats.length : state.mode === "simulate" ? state.sim.seats.length : pg ? pg.seats.length : state.play.seats.length;
  const min = state.mode === "analyze" ? 2 : 3;
  const max = state.mode === "analyze" ? 10 : 9;
  $("#add-seat").disabled = !canEdit || count >= max;
  $("#remove-seat").disabled = !canEdit || count <= min;
}

/* ---------- card picker ---------- */

let pickTarget = null;

function usedCards() {
  if (pickTarget && pickTarget.startsWith("track:")) return trackUsedCards();
  const a = state.analyze;
  const used = new Set();
  a.seats.forEach((s) => s.cards.forEach((c) => c && used.add(c)));
  a.board.forEach((c) => c && used.add(c));
  return used;
}

function getTarget(target) {
  if (target.startsWith("track:")) return trackGetTarget(target);
  const p = target.split(":");
  return p[0] === "board" ? state.analyze.board[+p[1]] : state.analyze.seats[+p[1]].cards[+p[2]];
}

function setTarget(target, code) {
  if (target.startsWith("track:")) return trackSetTarget(target, code);
  const p = target.split(":");
  if (p[0] === "board") state.analyze.board[+p[1]] = code;
  else state.analyze.seats[+p[1]].cards[+p[2]] = code;
  state.analyze.result = null;
}

function nextTarget(target) {
  if (target.startsWith("track:")) return trackNextTarget(target);
  const p = target.split(":");
  if (p[0] === "board") {
    const i = +p[1];
    return i < 2 && !state.analyze.board[i + 1] ? "board:" + (i + 1) : null;
  }
  return +p[2] === 0 && !state.analyze.seats[+p[1]].cards[1] ? "seat:" + p[1] + ":1" : null;
}

function openPicker(target) {
  pickTarget = target;
  const used = usedCards();
  const current = getTarget(target);
  if (current) used.delete(current);
  const p = target.split(":");
  const title = p[0] === "track" ? trackPickerTitle(target) : p[0] === "board"
    ? ["Flop card 1", "Flop card 2", "Flop card 3", "Turn", "River"][+p[1]]
    : (+p[1] === state.analyze.hero ? "Your card " : "Player " + (+p[1] + 1) + " card ") + (+p[2] + 1);
  $("#picker-title").textContent = title;
  let html = "";
  for (const s of SUITS) for (const r of RANKS) {
    const code = r + s;
    html += cardButton(code, 'data-choose="' + code + '" ' + (used.has(code) ? "disabled" : ""), false);
  }
  $("#picker-grid").innerHTML = html;
  $("#picker").classList.remove("hidden");
}

function closePicker() {
  $("#picker").classList.add("hidden");
  pickTarget = null;
}

/* ---------- panels ---------- */

function probRows(probs, labels) {
  return ["fold", "call", "raise"].map((k) =>
    '<div class="prob"><span>' + labels[k] + '</span><div class="bar ' + k + '"><i style="width:' + probs[k] * 100 + '%"></i></div><span>' + pct(probs[k], 0) + "</span></div>"
  ).join("");
}

function analyzePanel() {
  const a = state.analyze;
  const spot = analyzeSpot(a);
  const opt = (v, label, cur) => '<option value="' + v + '" ' + (String(cur) === String(v) ? "selected" : "") + ">" + label + "</option>";
  let html = '<h2>Analyze a hand</h2>' +
    '<p class="sub">Enter your cards and the board, then click the chip in front of each player to set what they have bet this street, including your own bet. Leave opponents\' cards empty to deal them random hands.</p>' +
    '<div class="fields two">' +
    '<label class="field">Pot from earlier streets<input type="number" min="0" step="any" data-a="potBefore" value="' + a.potBefore + '"></label>' +
    '<label class="field">Big blind<input type="number" min="0.01" step="any" data-a="bigBlind" value="' + a.bigBlind + '"></label></div>' +
    '<div class="spot-line" id="spot-line">' + spotLine(a, spot) + "</div>" +
    '<div class="row-btns tight">' + (spot.street === 0 ? '<button class="ghost" data-tool="blinds" title="Small and big blind in front of the blinds, everything else cleared">Post blinds</button>' : "") +
    '<button class="ghost" data-tool="collect" title="Move every bet into the pot, as when a street ends">Move bets into pot</button>' +
    '<button class="ghost" data-tool="clear-bets">Clear bets</button></div>' +
    '<div class="fields two" style="margin-top:10px">' +
    '<label class="field">Bets this street<select data-a="bets">' + opt("auto", "Auto (from the chips)", a.bets) + [0, 1, 2, 3, 4].map((v) => opt(v, v, a.bets)).join("") + "</select></label>" +
    '<label class="field">Precision<select data-a="iterations">' + opt(20000, "Fast (20k runouts)", a.iterations) + opt(100000, "Normal (100k)", a.iterations) + opt(500000, "Precise (500k)", a.iterations) + "</select></label></div>" +
    '<div class="fields two" style="margin-top:10px"><label class="field">Opponents play<select data-a="style">' +
    opt("balanced", "Balanced / unknown", a.style) + opt("station", "Loose: call too much", a.style) + opt("aggressive", "Aggressive: raise a lot", a.style) + opt("tight", "Tight: fold too much", a.style) +
    "</select></label></div>" +
    '<label class="check"><input type="checkbox" data-a="initiative" ' + (a.initiative ? "checked" : "") + "> I made the last raise on the previous street</label>" +
    '<div class="row-btns"><button class="primary" id="analyze-btn" ' + (a.loading ? "disabled" : "") + ">" + (a.loading ? '<span class="spinner"></span>Analyzing' : "Analyze") + "</button>" +
    '<button class="ghost" id="clear-btn">Clear cards</button></div>';
  if (a.error) html += '<div class="error">' + esc(a.error) + "</div>";
  return html + '<div id="analyze-result">' + analyzeResult(a) + "</div>";
}

function analyzeResult(a) {
  let html = "";
  const r = a.result;
  if (!r) return html;
  const adv = r.advice;
  const labels = adv.labels;
  const main = adv.pro || adv.cfr;
  if (main) {
    const best = ["fold", "call", "raise"].reduce((x, y) => (main[y] > main[x] ? y : x));
    const seen = adv.cfr.visits >= 65535 ? "65,000+" : adv.cfr.visits.toLocaleString();
    const styleNote = { balanced: "", station: " Adjusted for opponents who call too much.", aggressive: " Adjusted for opponents who raise a lot.", tight: " Adjusted for opponents who fold too much." }[a.style] || "";
    const changed = adv.pro && ["fold", "call", "raise"].some((k) => Math.abs(adv.pro[k] - adv.cfr[k]) > 0.005);
    html += '<div class="verdict"><div class="src">Pro bot recommendation</div>' +
      '<div class="big"><span class="act-' + best + '">' + labels[best] + '</span> <span style="font-size:15px;color:var(--muted)">' + pct(main[best], 0) + " of the time</span></div>" +
      probRows(main, labels) +
      '<div class="note" style="margin-top:8px">The bot mixes its actions the way an equilibrium strategy does. Its CFR blueprint met this spot ' + seen + " times in training." +
      (changed ? styleNote + " Blueprint alone: " + ["fold", "call", "raise"].map((k) => labels[k].toLowerCase() + " " + pct(adv.cfr[k], 0)).join(", ") + "." : "") + "</div></div>";
  }
  const h = r.hero;
  const s = r.spot;
  const plural = (k, word) => k + " " + word + (k === 1 ? "" : "s");
  html += '<div class="stats">' +
    '<div class="stat"><div class="k">Your hand</div><div class="v" style="font-size:14px">' + esc(h.hand) + "</div></div>" +
    '<div class="stat"><div class="k">Equity</div><div class="v">' + pct(h.equity) + "</div></div>" +
    '<div class="stat"><div class="k">Need to call</div><div class="v">' + pct(h.required_equity) + "</div></div>" +
    '<div class="stat"><div class="k">EV of calling</div><div class="v ' + (h.ev_call >= 0 ? "pos" : "neg") + '">' + signed(h.ev_call, 2) + "</div></div></div>" +
    '<div class="math"><b>Pot odds:</b> ' + esc(h.math_verdict) + " A fair share with " + plural(s.opponents, "opponent") + " is " + pct(h.fair_share, 0) + ".</div>" +
    '<div class="chips"><span>' + s.street + "</span><span>" + s.position + "</span><span>" + plural(s.opponents, "opponent") + "</span>" +
    (s.street !== "preflop" ? "<span>" + s.behind + " act after you</span>" : "") + "<span>" + plural(s.bets_this_street, "bet") + " this street</span></div>" +
    "<h3>Equity by player</h3>";
  for (const p of r.players) {
    const who = p.seat === h.seat ? "You" : "Player " + (p.seat + 1);
    html += '<div class="eq-row"><span>' + who + '</span><span class="cards-inline">' + (p.random_hand ? '<span style="color:var(--muted)">random</span>' : esc(p.cards)) + "</span>" +
      '<div class="bar eq"><i style="width:' + p.equity * 100 + '%"></i></div><span style="text-align:right">' + pct(p.equity) + "</span></div>";
  }
  html += '<div class="note">Equity counts ties as split pots. The bot was trained on 0.5/1 fixed-limit hold\'em, where a bet is 1 big blind preflop and on the flop and 2 on the turn and river, so its advice fits best when the bets you enter are close to that size.</div>';
  return html;
}

function seatLabel(seats, i) {
  return seats[i] === "you" ? "You" : "Seat " + (i + 1) + " (" + seats[i] + ")";
}

function logRow(e, i, step, seats) {
  const cls = i === step ? "cur" : i > step ? "future" : "";
  let text = "";
  let why = "";
  if (e.type === "deal") text = "New hand. " + seatLabel(seats, e.button) + (seats[e.button] === "you" ? " have" : " has") + " the button.";
  else if (e.type === "blind") text = seatLabel(seats, e.seat) + (seats[e.seat] === "you" ? " post" : " posts") + " the " + (e.amount === 0.5 ? "small" : "big") + " blind";
  else if (e.type === "street") {
    return '<div class="street-row ' + cls + '" data-goto="' + i + '">' + e.street[0].toUpperCase() + e.street.slice(1) + ": " + e.board.join(" ") + " \u00b7 pot " + num(e.pot) + "</div>";
  } else if (e.type === "action") {
    const amount = e.action === "raise" ? " to " + num(e.to) : e.amount ? " " + num(e.amount) : "";
    text = seatLabel(seats, e.seat) + " " + (seats[e.seat] === "you" ? ACTION_WORD_YOU : ACTION_WORD)[e.action] + amount;
    if (e.why) {
      const w = e.why;
      why = "equity " + pct(w.equity, 0) + " vs " + w.opponents + " random hand" + (w.opponents === 1 ? "" : "s") + (w.pot_odds ? ", pot odds " + pct(w.pot_odds, 0) : "");
      if (w.policy) why += " \u00b7 strategy: fold " + pct(w.policy.fold, 0) + ", call " + pct(w.policy.call, 0) + ", raise " + pct(w.policy.raise, 0);
    }
  } else if (e.type === "showdown") text = "Showdown: " + Object.entries(e.strengths).map(([s, v]) => seatLabel(seats, +s) + (seats[+s] === "you" ? " show " : " shows ") + v).join("; ");
  else if (e.type === "result") text = "Result: " + e.winners.map((w) => seatLabel(seats, w) + (seats[w] === "you" ? " win " : " wins ") + num(e.pot / e.winners.length)).join(", ");
  return '<div class="' + cls + '" data-goto="' + i + '">' + esc(text) + (why ? '<div class="why">' + esc(why) + "</div>" : "") + "</div>";
}

function simulatePanel() {
  const s = state.sim;
  let html = '<h2>Simulate bots</h2><p class="sub">Choose a bot for each seat, then run thousands of hands or deal one and watch it play out.</p>' +
    '<div class="fields two"><label class="field">Hands to simulate<input type="number" min="100" max="500000" step="1000" data-s="hands" value="' + s.hands + '"></label></div>' +
    '<div class="row-btns"><button class="primary" id="sim-run" ' + (s.loading ? "disabled" : "") + ">" + (s.loading === "sim" ? '<span class="spinner"></span>Simulating' : "Run simulation") + "</button>" +
    '<button class="ghost" id="sim-deal" ' + (s.loading ? "disabled" : "") + ">" + (s.loading === "deal" ? "Dealing\u2026" : s.replay ? "Deal another hand" : "Deal one hand") + "</button></div>";
  if (s.error) html += '<div class="error">' + esc(s.error) + "</div>";
  if (s.replay) {
    const ev = s.replay.events;
    html += "<h3>Hand replay</h3><div class=\"controls\">" +
      '<button class="ghost" data-step="first" title="First">\u23ee</button><button class="ghost" data-step="prev" title="Back">\u25c0</button>' +
      '<span class="grow">' + (s.step + 1) + " / " + ev.length + "</span>" +
      '<button class="ghost" data-step="next" title="Forward">\u25b6</button><button class="ghost" data-step="last" title="Last">\u23ed</button>' +
      '<button class="ghost" data-step="auto">' + (s.timer ? "Pause" : "Auto") + '</button><button class="ghost" id="sim-edit">Edit table</button></div>' +
      '<div class="log">' + ev.map((e, i) => logRow(e, i, s.step, s.seats)).join("") + "</div>";
  }
  if (s.result) {
    const maxAbs = Math.max(...s.result.rows.map((r) => Math.abs(r.bb100) + r.ci95), 1);
    html += "<h3>Results over " + s.result.hands.toLocaleString() + " hands</h3>" +
      '<table class="results"><tr><th>Bot</th><th>bb/100</th><th>&plusmn;95%</th><th>VPIP</th><th>PFR</th></tr>';
    for (const r of s.result.rows) {
      const bar = r.bb100 >= 0
        ? "left:50%;width:" + (r.bb100 / maxAbs) * 50 + "%;background:var(--good)"
        : "right:50%;width:" + (-r.bb100 / maxAbs) * 50 + "%;background:var(--bad)";
      html += "<tr><td>" + esc(r.label) + '<div class="zero-bar"><i style="' + bar + '"></i></div></td>' +
        '<td><span class="' + (r.bb100 >= 0 ? "pos" : "neg") + '">' + signed(r.bb100) + "</span></td><td>" + r.ci95.toFixed(1) + "</td><td>" + r.vpip + "%</td><td>" + r.pfr + "%</td></tr>";
    }
    html += '</table><div class="note">bb/100 is big blinds won per 100 hands, with a 95% confidence interval. Seats are reshuffled between chunks of hands so position luck evens out.</div>';
  }
  html += '<div class="legend"><h3>The bots</h3>' + state.bots.map((b) => "<div><b>" + esc(b.name) + "</b> \u2014 " + esc(b.description) + "</div>").join("") + "</div>";
  return html;
}

function playPanel() {
  const p = state.play;
  const g = p.game;
  const hintBox = '<label class="check"><input type="checkbox" data-p="hint" ' + (p.hint ? "checked" : "") + "> Show the pro bot's advice on my turns</label>";
  let html = "<h2>Play vs bots</h2>";
  if (!g) {
    html += '<p class="sub">Set one seat to You, choose bots for the others, and sit down. Stakes are 0.5/1 fixed-limit: bets are 1 big blind before the turn and 2 after.</p>' +
      hintBox + '<button class="primary" id="play-start" ' + (p.loading ? "disabled" : "") + ">Sit down and deal</button>";
    if (p.error) html += '<div class="error">' + esc(p.error) + "</div>";
    return html;
  }
  const total = g.totals[g.hero];
  html += '<div class="stats"><div class="stat"><div class="k">Hands played</div><div class="v">' + g.hands + "</div></div>" +
    '<div class="stat"><div class="k">Your result</div><div class="v ' + (total >= 0 ? "pos" : "neg") + '">' + signed(total) + " bb</div></div></div>";
  if (g.decision) {
    const d = g.decision;
    const tb = tableFromEvents(g.events, g.seats.length);
    const mine = tb.bets[g.hero] || 0;
    const top = Math.max(0, ...tb.bets);
    const raiseText = d.labels.raise === "Bet" ? "Bet " + num(d.bet_size) : "Raise to " + num(mine + d.to_call + d.bet_size);
    html += '<div class="decision"><b>Your turn</b> \u00b7 ' + d.street + " \u00b7 pot " + num(d.pot) + " bb" +
      '<div class="bet-facts"><span>Your bet <b>' + num(mine) + "</b></span><span>Biggest bet <b>" + num(top) + "</b></span><span>To call <b>" + num(d.to_call) + "</b></span></div>" +
      '<div class="acts">' + (d.to_call > 0 ? '<button class="btn-fold" data-act="f">Fold</button>' : "") +
      '<button class="btn-call" data-act="c">' + d.labels.call + (d.to_call ? " " + num(d.to_call) : "") + "</button>" +
      (d.labels.raise ? '<button class="btn-raise" data-act="r">' + raiseText + "</button>" : "") + "</div>";
    if (g.hint) {
      const h = g.hint;
      html += '<div class="note">Your equity vs ' + h.opponents + " random hand" + (h.opponents === 1 ? "" : "s") + ": <b>" + pct(h.equity) + "</b>" + (h.pot_odds ? ", pot odds need " + pct(h.pot_odds) : "") + ". The pro bot would:</div>";
      if (h.policy) html += probRows(h.policy, { fold: "Fold", call: d.labels.call, raise: d.labels.raise || "Raise" });
    }
    html += "</div>";
  } else {
    html += '<button class="primary" id="play-deal" ' + (p.loading ? "disabled" : "") + ">" + (g.hands ? "Deal next hand" : "Deal first hand") + "</button>" +
      '<div class="note">Between hands you can add or remove players and swap bots; totals of the players who stay are kept.</div>';
  }
  html += hintBox;
  if (p.error) html += '<div class="error">' + esc(p.error) + "</div>";
  if (g.events.length) html += '<h3>This hand</h3><div class="log">' + g.events.map((e, i) => logRow(e, i, g.events.length - 1, g.seats)).join("") + "</div>";
  html += '<h3>Table totals</h3><table class="results"><tr><th>Seat</th><th>bb</th></tr>' +
    g.seats.map((s, i) => "<tr><td>" + esc(seatLabel(g.seats, i)) + '</td><td><span class="' + (g.totals[i] >= 0 ? "pos" : "neg") + '">' + signed(g.totals[i]) + "</span></td></tr>").join("") +
    '</table><button class="ghost" id="play-leave" style="margin-top:12px;width:100%">Leave table</button>';
  return html;
}

function renderPanel() {
  const panel = $("#panel");
  panel.innerHTML = state.mode === "analyze" ? analyzePanel() : state.mode === "simulate" ? simulatePanel() : playPanel();
  const cur = panel.querySelector(".log .cur");
  if (cur) cur.scrollIntoView({ block: "nearest" });
}

function render() {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
  if (state.mode === "track") return renderTrack();
  renderTable();
  renderPanel();
}

/* ---------- actions ---------- */

async function runAnalyze() {
  const a = state.analyze;
  a.error = null;
  const filled = a.board.filter(Boolean).length;
  if (!a.board.slice(0, filled).every(Boolean)) {
    a.error = "Fill the board in order: the three flop cards, then the turn, then the river.";
    return render();
  }
  const spot = analyzeSpot(a);
  a.loading = true;
  render();
  try {
    a.result = await api("/api/analyze", {
      seats: a.seats.map((s, i) => ({ name: i === a.hero ? "You" : "Player " + (i + 1), cards: s.cards[0] && s.cards[1] ? s.cards.join("") : "", folded: s.folded })),
      hero: a.hero,
      button: a.button,
      board: a.board.filter(Boolean).join(""),
      pot: spot.pot,
      to_call: spot.toCall,
      big_blind: +a.bigBlind,
      bets: a.bets === "auto" ? spot.autoBets : +a.bets,
      initiative: a.initiative,
      iterations: a.iterations,
      style: a.style,
    });
  } catch (e) {
    a.error = e.message;
    a.result = null;
  }
  a.loading = false;
  render();
}

function stopAuto() {
  if (state.sim.timer) clearInterval(state.sim.timer);
  state.sim.timer = null;
}

function startAuto() {
  stopAuto();
  state.sim.timer = setInterval(() => {
    const s = state.sim;
    if (!s.replay || s.step >= s.replay.events.length - 1) { stopAuto(); render(); return; }
    s.step += 1;
    render();
  }, 850);
}

async function runSim(kind) {
  const s = state.sim;
  s.error = null;
  s.loading = kind;
  stopAuto();
  render();
  try {
    if (kind === "sim") s.result = await api("/api/simulate", { bots: s.seats, hands: +s.hands });
    else {
      s.replay = await api("/api/hand", { bots: s.seats });
      s.step = 0;
      startAuto();
    }
  } catch (e) {
    s.error = e.message;
  }
  s.loading = null;
  render();
}

async function playCall(path, body) {
  const p = state.play;
  p.error = null;
  p.loading = true;
  render();
  try {
    const g = await api(path, body);
    p.game = Object.assign({}, p.game, g);
    if (!g.hint) delete p.game.hint;
    if (!g.decision) delete p.game.decision;
  } catch (e) {
    p.error = e.message;
  }
  p.loading = false;
  render();
}

async function playEdit(body) {
  const p = state.play;
  p.error = null;
  p.loading = true;
  render();
  try {
    const g = await api("/api/play/" + p.game.id + "/seats", body);
    p.game = Object.assign({}, p.game, g);
    delete p.game.hint;
    delete p.game.decision;
    p.seats = g.seats.slice();
  } catch (e) {
    p.error = e.message;
  }
  p.loading = false;
  render();
}

async function startGame() {
  const p = state.play;
  if (p.seats.filter((s) => s === "you").length !== 1) { p.error = "Set exactly one seat to You."; return render(); }
  p.error = null;
  p.loading = true;
  render();
  try {
    p.game = await api("/api/play", { bots: p.seats });
  } catch (e) {
    p.error = e.message;
    p.loading = false;
    return render();
  }
  await playCall("/api/play/" + p.game.id + "/deal?hint=" + p.hint);
}

document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button, [data-goto]");
  if (!t) {
    if (ev.target.id === "picker") closePicker();
    return;
  }
  const a = state.analyze;
  const d = t.dataset;
  if (d.mode) {
    stopAuto();
    state.mode = d.mode;
    if (d.mode === "track" && !state.track.history) loadHistory();
    return render();
  }
  if (d.pick) return openPicker(d.pick);
  if (d.choose) {
    const target = pickTarget;
    setTarget(target, d.choose);
    const next = nextTarget(target);
    render();
    return next ? openPicker(next) : closePicker();
  }
  if (t.id === "picker-clear") { if (pickTarget) setTarget(pickTarget, null); closePicker(); return render(); }
  if (t.id === "picker-close") return closePicker();
  if (state.mode === "track") {
    if (t.id === "add-seat") return trackAddSeat();
    if (t.id === "remove-seat") return trackRemoveSeat();
    return;
  }
  if (d.dealer !== undefined) { a.button = +d.dealer; a.result = null; return render(); }
  if (d.hero !== undefined) { a.hero = +d.hero; a.seats[a.hero].folded = false; a.result = null; return render(); }
  if (d.fold !== undefined) { const s = a.seats[+d.fold]; s.folded = !s.folded; a.result = null; return render(); }
  if (t.id === "analyze-btn") return runAnalyze();
  if (t.id === "clear-btn") { a.seats.forEach((s) => (s.cards = [null, null])); a.board = [null, null, null, null, null]; a.result = null; return render(); }
  if (t.id === "add-seat") {
    if (state.mode === "analyze") { a.seats.push({ cards: [null, null], folded: false, bet: 0 }); a.result = null; }
    else if (state.mode === "simulate") { state.sim.seats.push("tag"); state.sim.result = null; }
    else if (state.play.game) return playEdit({ op: "add", bot: "tag" });
    else state.play.seats.push("tag");
    return render();
  }
  if (t.id === "remove-seat" || d.remove !== undefined) {
    if (state.mode === "analyze") {
      const idx = d.remove !== undefined ? +d.remove : a.seats.length - 1 === a.hero ? a.seats.length - 2 : a.seats.length - 1;
      removeAnalyzeSeat(idx);
    } else if (state.mode === "simulate") {
      state.sim.seats.splice(d.remove !== undefined ? +d.remove : state.sim.seats.length - 1, 1);
      state.sim.result = null;
    } else {
      const g = state.play.game;
      const seats = g ? g.seats : state.play.seats;
      const idx = d.remove !== undefined ? +d.remove : seats[seats.length - 1] === "you" ? seats.length - 2 : seats.length - 1;
      if (g) return playEdit({ op: "remove", seat: idx });
      seats.splice(idx, 1);
    }
    return render();
  }
  if (d.tool) {
    const spot = analyzeSpot(a);
    if (d.tool === "collect") { a.potBefore = spot.pot; a.seats.forEach((s) => (s.bet = 0)); }
    else if (d.tool === "clear-bets") a.seats.forEach((s) => (s.bet = 0));
    else if (d.tool === "blinds") {
      const n = a.seats.length;
      const bb = +a.bigBlind > 0 ? +a.bigBlind : 1;
      const sb = n === 2 ? a.button : (a.button + 1) % n;
      const big = n === 2 ? (a.button + 1) % n : (a.button + 2) % n;
      a.seats.forEach((s) => (s.bet = 0));
      a.seats[sb].bet = bb / 2;
      a.seats[big].bet = bb;
      a.potBefore = 0;
    }
    a.result = null;
    return render();
  }
  if (t.id === "sim-run") return runSim("sim");
  if (t.id === "sim-deal") return runSim("deal");
  if (t.id === "sim-edit") { stopAuto(); state.sim.replay = null; return render(); }
  if (d.step) {
    const s = state.sim;
    const last = s.replay.events.length - 1;
    if (d.step === "auto") {
      if (s.timer) stopAuto();
      else { if (s.step >= last) s.step = 0; startAuto(); }
      return render();
    }
    stopAuto();
    s.step = { first: 0, prev: Math.max(0, s.step - 1), next: Math.min(last, s.step + 1), last: last }[d.step];
    return render();
  }
  if (d.goto !== undefined && state.mode === "simulate" && state.sim.replay) { stopAuto(); state.sim.step = +d.goto; return render(); }
  if (t.id === "play-start") return startGame();
  if (t.id === "play-deal") return playCall("/api/play/" + state.play.game.id + "/deal?hint=" + state.play.hint);
  if (d.act) return playCall("/api/play/" + state.play.game.id + "/act", { action: d.act, hint: state.play.hint });
  if (t.id === "play-leave") { state.play.game = null; return render(); }
});

document.addEventListener("change", (ev) => {
  const t = ev.target;
  const a = state.analyze;
  const d = t.dataset;
  if (d.bet !== undefined || d.a === "potBefore" || d.a === "bigBlind") return;
  if (d.a) {
    if (d.a === "initiative") a.initiative = t.checked;
    else if (d.a === "bets" || d.a === "style") a[d.a] = t.value;
    else if (d.a === "iterations") a.iterations = +t.value;
    else a[d.a] = t.value === "" ? 0 : +t.value;
    a.result = null;
    return render();
  }
  if (d.s) { state.sim.hands = +t.value; return; }
  if (d.p === "hint") { state.play.hint = t.checked; return; }
  if (d.bot !== undefined) {
    const i = +d.bot;
    if (state.mode === "play" && state.play.game) return playEdit({ op: "set", seat: i, bot: t.value });
    if (state.mode === "simulate") { state.sim.seats[i] = t.value; state.sim.result = null; }
    else {
      const seats = state.play.seats;
      if (t.value === "you") seats.forEach((s, j) => { if (s === "you") seats[j] = "tag"; });
      seats[i] = t.value;
    }
    return render();
  }
});

document.addEventListener("input", (ev) => {
  const t = ev.target;
  const a = state.analyze;
  const d = t.dataset;
  if (d.bet !== undefined) {
    a.seats[+d.bet].bet = t.value === "" ? 0 : Math.max(0, +t.value || 0);
    return refreshAnalyzeLive();
  }
  if (d.a === "potBefore" || d.a === "bigBlind") {
    a[d.a] = t.value === "" ? 0 : +t.value;
    return refreshAnalyzeLive();
  }
});

document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") closePicker();
});

(async function init() {
  try {
    state.bots = (await api("/api/meta", undefined, "GET")).bots;
  } catch (e) {
    state.bots = [];
  }
  render();
})();
