/* Record a hand: you enter every card and every action, the app keeps the pot, the stacks and a saved history. */

const STREET_TITLES = ["Preflop", "Flop", "Turn", "River"];
const BOARD_FOR_STREET = [0, 3, 4, 5];

state.track = {
  setup: {
    players: [
      { name: "You", stack: 100 },
      { name: "Player 2", stack: 100 },
      { name: "Player 3", stack: 100 },
      { name: "Player 4", stack: 100 },
      { name: "Player 5", stack: 100 },
    ],
    hero: 0,
    button: 0,
    sb: 0.5,
    bb: 1,
    startPot: 0,
  },
  hand: null,
  undo: [],
  history: null,
  advice: null,
  adviceKey: null,
  adviceLoading: false,
  raiseTo: "",
  picked: [],
  showdown: null,
  error: null,
  confirmClear: false,
  saved: null,
};

const T = () => state.track;
const canAct = (h, i) => !h.players[i].folded && !h.players[i].allin;
const liveSeats = (h) => h.players.map((_, i) => i).filter((i) => !h.players[i].folded);
const potTotal = (h) => h.startPot + h.players.reduce((s, p) => s + p.total, 0);
const round2 = (x) => Math.round(x * 100) / 100;

function nextActor(h, from, pred) {
  const n = h.players.length;
  for (let k = 1; k <= n; k++) {
    const i = (from + k) % n;
    if (pred ? pred(i) : canAct(h, i)) return i;
  }
  return null;
}

function blindSeats(n, button) {
  return n === 2 ? [button, (button + 1) % n] : [(button + 1) % n, (button + 2) % n];
}

function postChips(h, i, amount) {
  const p = h.players[i];
  const a = Math.min(amount, p.stack);
  p.stack = round2(p.stack - a);
  p.bet = round2(p.bet + a);
  p.total = round2(p.total + a);
  if (p.stack <= 0) { p.stack = 0; p.allin = true; }
  return a;
}

async function loadHistory() {
  try {
    T().history = await api("/api/tracker", undefined, "GET");
  } catch (e) {
    T().error = e.message;
  }
  if (state.mode === "track") render();
}

function startHand() {
  const t = T();
  const s = t.setup;
  const n = s.players.length;
  const names = s.players.map((p) => String(p.name).trim());
  t.error = null;
  if (names.some((x) => !x) || new Set(names).size !== n) { t.error = "Give every player a different name, so their history stays separate."; return render(); }
  const broke = s.players.find((p) => !(+p.stack > 0));
  if (broke) { t.error = (String(broke.name).trim() || "A player") + " has no chips. Give them a new stack (a rebuy) or remove them from the table."; return render(); }
  if (!(+s.bb > 0) || +s.sb < 0) { t.error = "Set the blinds first."; return render(); }
  const h = {
    players: s.players.map((p, i) => ({ name: names[i], start: +p.stack, stack: +p.stack, cards: [null, null], folded: false, allin: false, bet: 0, total: 0, last: null })),
    hero: s.hero, button: s.button, sb: +s.sb, bb: +s.bb, startPot: Math.max(0, +s.startPot || 0),
    board: [null, null, null, null, null], street: 0, phase: "betting",
    currentBet: 0, lastRaise: +s.bb, numBets: 1, acted: Array(n).fill(false),
    lastAggressor: null, prevAggressor: null, actions: [], toAct: null, pay: null, winners: [], shown: [],
  };
  const [sbSeat, bbSeat] = blindSeats(n, h.button);
  const sbPaid = postChips(h, sbSeat, h.sb);
  h.players[sbSeat].last = { text: "SB " + num(sbPaid), kind: "check" };
  const bbPaid = postChips(h, bbSeat, h.bb);
  h.players[bbSeat].last = { text: "BB " + num(bbPaid), kind: "check" };
  h.currentBet = Math.max(h.players[sbSeat].bet, h.players[bbSeat].bet);
  h.toAct = nextActor(h, bbSeat);
  t.hand = h;
  t.undo = [];
  t.advice = null;
  t.adviceKey = null;
  t.raiseTo = "";
  t.picked = [];
  t.showdown = null;
  t.saved = null;
  advance(h, true);
  render();
  openPicker("track:seat:" + h.hero + ":0");
}

function legal(h) {
  const i = h.toAct;
  const p = h.players[i];
  const toCall = Math.max(0, round2(h.currentBet - p.bet));
  const others = h.players.filter((_, j) => j !== i && canAct(h, j)).length;
  const maxTo = round2(p.bet + p.stack);
  const minTo = Math.min(maxTo, round2(h.currentBet + Math.max(h.lastRaise, h.bb)));
  const limitTo = Math.min(maxTo, round2(h.currentBet + (h.street >= 2 ? 2 : 1) * h.bb));
  return {
    toCall, call: Math.min(toCall, p.stack), canRaise: p.stack > toCall && others > 0,
    minTo, maxTo, suggestTo: Math.max(minTo, limitTo), isBet: h.currentBet === 0,
  };
}

function act(kind) {
  const t = T();
  const h = t.hand;
  const i = h.toAct;
  const p = h.players[i];
  const L = legal(h);
  t.error = null;
  let to = 0;
  if (kind === "raise") {
    to = round2(+t.raiseTo || L.suggestTo);
    if (to > L.maxTo) to = L.maxTo;
    if (to < L.minTo && to < L.maxTo) { t.error = (L.isBet ? "The smallest bet is " : "The smallest raise is to ") + num(L.minTo) + "."; return render(); }
    if (to <= h.currentBet) { t.error = "A raise has to be more than the current bet of " + num(h.currentBet) + "."; return render(); }
  }
  t.undo.push(JSON.stringify(h));
  const rec = { street: h.street, seat: i, action: kind, facing: L.toCall, amount: 0, to: p.bet };
  if (kind === "fold") {
    p.folded = true;
    p.last = { text: "fold", kind: "fold" };
  } else if (kind === "call") {
    const a = postChips(h, i, L.call);
    rec.action = L.toCall > 0 ? "call" : "check";
    rec.amount = a;
    rec.to = p.bet;
    p.last = { text: rec.action + (a ? " " + num(a) : "") + (p.allin ? " (all-in)" : ""), kind: rec.action };
  } else {
    const before = h.currentBet;
    const a = postChips(h, i, round2(to - p.bet));
    const inc = round2(p.bet - before);
    if (inc >= h.lastRaise) h.lastRaise = inc;
    h.currentBet = p.bet;
    h.numBets += 1;
    h.acted = h.acted.map(() => false);
    h.lastAggressor = i;
    rec.action = before === 0 ? "bet" : "raise";
    rec.amount = a;
    rec.to = p.bet;
    p.last = { text: (rec.action === "bet" ? "bet " : "raise to ") + num(p.bet) + (p.allin ? " (all-in)" : ""), kind: rec.action };
  }
  h.acted[i] = true;
  h.actions.push(rec);
  t.raiseTo = "";
  t.advice = null;
  advance(h, false);
  render();
  if (h.phase === "deal") {
    const need = BOARD_FOR_STREET[h.street + 1];
    const missing = h.board.slice(0, need).findIndex((c) => !c);
    if (missing >= 0) openPicker("track:board:" + missing);
  }
}

function advance(h, fromStart) {
  const live = liveSeats(h);
  if (live.length === 1) return finishUncontested(h, live[0]);
  const pending = (i) => canAct(h, i) && (!h.acted[i] || h.players[i].bet < h.currentBet);
  const actors = live.filter((i) => canAct(h, i));
  const anyPending = actors.some(pending);
  if (!anyPending || (actors.length === 1 && h.players[actors[0]].bet >= h.currentBet && !(h.street === 0 && fromStart))) {
    h.toAct = null;
    h.phase = h.street === 3 ? "showdown" : "deal";
    return;
  }
  const from = h.toAct === null || fromStart ? h.toAct ?? h.button : h.toAct;
  h.toAct = pending(from) && fromStart ? from : nextActor(h, from, pending);
}

function startStreet() {
  const t = T();
  const h = t.hand;
  const need = BOARD_FOR_STREET[h.street + 1];
  if (h.board.slice(0, need).some((c) => !c)) { t.error = "Pick the " + STREET_TITLES[h.street + 1].toLowerCase() + " card" + (need === 3 ? "s" : "") + " first."; return render(); }
  t.undo.push(JSON.stringify(h));
  t.error = null;
  h.street += 1;
  h.players.forEach((p) => { p.bet = 0; if (!p.folded) p.last = null; });
  h.currentBet = 0;
  h.lastRaise = h.bb;
  h.numBets = 0;
  h.prevAggressor = h.lastAggressor;
  h.lastAggressor = null;
  h.acted = h.acted.map(() => false);
  h.phase = "betting";
  h.toAct = h.button;
  const actors = liveSeats(h).filter((i) => canAct(h, i));
  if (actors.length <= 1) { h.toAct = null; h.phase = h.street === 3 ? "showdown" : "deal"; }
  else h.toAct = nextActor(h, h.button);
  t.advice = null;
  render();
}

function potsFor(h) {
  const live = liveSeats(h);
  const levels = [...new Set(live.map((i) => h.players[i].total))].sort((a, b) => a - b);
  const pots = [];
  let prev = 0;
  levels.forEach((level, k) => {
    let amount = h.players.reduce((s, p) => s + Math.max(0, Math.min(p.total, level) - Math.min(p.total, prev)), 0);
    if (k === 0) amount += h.startPot;
    if (k === levels.length - 1) amount += h.players.reduce((s, p) => s + Math.max(0, p.total - level), 0);
    pots.push({ amount: round2(amount), eligible: live.filter((i) => h.players[i].total >= level) });
    prev = level;
  });
  return pots;
}

function payout(h, winnersOf) {
  const pay = Array(h.players.length).fill(0);
  const won = new Set();
  for (const pot of potsFor(h)) {
    const w = winnersOf(pot.eligible);
    w.forEach((i) => { pay[i] = round2(pay[i] + pot.amount / w.length); won.add(i); });
  }
  return { pay, winners: [...won] };
}

function finishUncontested(h, w) {
  h.toAct = null;
  const pay = Array(h.players.length).fill(0);
  pay[w] = round2(potTotal(h));
  finishHand(h, pay, [w], []);
}

async function findWinner() {
  const t = T();
  const h = t.hand;
  const live = liveSeats(h);
  if (h.board.some((c) => !c)) { t.error = "Fill in all five board cards first."; return render(); }
  if (live.some((i) => !(h.players[i].cards[0] && h.players[i].cards[1]))) {
    t.error = "Enter the cards of every player at showdown, or tick the winner below.";
    return render();
  }
  t.error = null;
  try {
    const holes = {};
    live.forEach((i) => (holes[i] = h.players[i].cards.join("")));
    const r = await api("/api/showdown", { board: h.board.join(""), holes });
    t.showdown = r.hands;
  } catch (e) {
    t.error = e.message;
    return render();
  }
  const strength = (i) => t.showdown[i].strength;
  const { pay, winners } = payout(h, (eligible) => {
    const best = Math.max(...eligible.map(strength));
    return eligible.filter((i) => strength(i) === best);
  });
  finishHand(h, pay, winners, live);
}

function awardPicked() {
  const t = T();
  const h = t.hand;
  if (!t.picked.length) { t.error = "Tick who won, or enter everyone's cards and use Find the winner."; return render(); }
  const live = liveSeats(h);
  const { pay, winners } = payout(h, (eligible) => {
    const w = eligible.filter((i) => t.picked.includes(i));
    return w.length ? w : eligible;
  });
  const shown = live.filter((i) => h.players[i].cards[0] && h.players[i].cards[1]);
  finishHand(h, pay, winners, shown.length ? shown : live);
}

async function finishHand(h, pay, winners, shown) {
  const t = T();
  h.pay = pay;
  h.winners = winners;
  h.shown = shown;
  h.phase = "done";
  h.toAct = null;
  h.players.forEach((p, i) => { p.stack = round2(p.stack + pay[i]); });
  const record = {
    players: h.players.map((p, i) => ({
      name: p.name, stack: p.start, cards: p.cards[0] && p.cards[1] && (i === h.hero || shown.includes(i)) ? p.cards.join("") : "",
    })),
    hero: h.hero, button: h.button, blinds: [h.sb, h.bb], start_pot: h.startPot,
    board: h.board.filter(Boolean).join(""), actions: h.actions, winners, showdown: shown,
    pot: round2(potTotal(h)), net: Object.fromEntries(h.players.map((p, i) => [p.name, round2(pay[i] - p.total)])),
  };
  render();
  try {
    t.history = await api("/api/tracker/hands", record);
    t.saved = t.history.total_hands;
  } catch (e) {
    t.error = e.message;
  }
  render();
}

function nextHand() {
  const t = T();
  const h = t.hand;
  t.setup.players = h.players.map((p) => ({ name: p.name, stack: round2(p.stack) }));
  const n = h.players.length;
  t.setup.button = nextActor(h, h.button, (i) => h.players[i].stack > 0) ?? (h.button + 1) % n;
  t.hand = null;
  t.undo = [];
  startHand();
}

function undo() {
  const t = T();
  if (!t.undo.length) return;
  const cur = t.hand;
  t.hand = JSON.parse(t.undo.pop());
  t.hand.board = cur.board;
  t.hand.players.forEach((p, i) => (p.cards = cur.players[i].cards));
  t.advice = null;
  t.adviceKey = null;
  t.error = null;
  render();
}

function adviceKey(h) {
  return [h.actions.length, h.street, h.board.join(","), h.players.map((p) => p.cards.join("")).join("|")].join("/");
}

async function fetchAdvice() {
  const t = T();
  const h = t.hand;
  const key = adviceKey(h);
  t.adviceKey = key;
  t.adviceLoading = true;
  const L = legal(h);
  try {
    const r = await api("/api/tracker/advice", {
      seats: h.players.map((p) => ({ name: p.name, cards: p.cards[0] && p.cards[1] ? p.cards.join("") : "", folded: p.folded })),
      hero: h.hero,
      button: h.button,
      board: h.board.slice(0, BOARD_FOR_STREET[h.street]).join(""),
      pot: round2(potTotal(h)),
      to_call: L.toCall,
      big_blind: h.bb,
      bets: Math.min(4, Math.max(h.street === 0 ? 1 : 0, h.numBets)),
      initiative: h.prevAggressor === h.hero,
      iterations: 40000,
    });
    if (T().hand === h && T().adviceKey === key) T().advice = r;
  } catch (e) {
    if (T().hand === h) T().advice = { error: e.message };
  }
  T().adviceLoading = false;
  if (state.mode === "track") render();
}

function maybeAdvise() {
  const t = T();
  const h = t.hand;
  if (!h || h.phase !== "betting" || h.toAct !== h.hero || t.adviceLoading) return;
  if (!(h.players[h.hero].cards[0] && h.players[h.hero].cards[1])) return;
  if (h.board.slice(0, BOARD_FOR_STREET[h.street]).some((c) => !c)) return;
  if (t.adviceKey === adviceKey(h) && t.advice) return;
  fetchAdvice();
}

/* ---------- card picker hooks ---------- */

function trackUsedCards() {
  const h = T().hand;
  const used = new Set();
  if (!h) return used;
  h.players.forEach((p) => p.cards.forEach((c) => c && used.add(c)));
  h.board.forEach((c) => c && used.add(c));
  return used;
}

function trackGetTarget(target) {
  const p = target.split(":");
  const h = T().hand;
  return p[1] === "board" ? h.board[+p[2]] : h.players[+p[2]].cards[+p[3]];
}

function trackSetTarget(target, code) {
  const p = target.split(":");
  const h = T().hand;
  if (p[1] === "board") h.board[+p[2]] = code;
  else h.players[+p[2]].cards[+p[3]] = code;
  T().advice = null;
  T().adviceKey = null;
}

function trackNextTarget(target) {
  const p = target.split(":");
  const h = T().hand;
  if (p[1] === "board") {
    const i = +p[2];
    return i < 2 && !h.board[i + 1] ? "track:board:" + (i + 1) : null;
  }
  return +p[3] === 0 && !h.players[+p[2]].cards[1] ? "track:seat:" + p[2] + ":1" : null;
}

function trackPickerTitle(target) {
  const p = target.split(":");
  if (p[1] === "board") return ["Flop card 1", "Flop card 2", "Flop card 3", "Turn", "River"][+p[2]];
  const h = T().hand;
  return (+p[2] === h.hero ? "Your card " : h.players[+p[2]].name + " card ") + (+p[3] + 1);
}

/* ---------- rendering ---------- */

function hudParts(name) {
  const hist = T().history;
  const s = hist && hist.players[name];
  if (!s || !s.hands) return { text: '<span class="hud muted">no history yet</span>', tag: "" };
  const pc = (x) => (x === null || x === undefined ? "\u2013" : Math.round(x * 100));
  const facedBets = s.counts[2];
  let tag = "";
  if ((s.caught_bluffing >= 2 && s.caught_bluffing >= 0.3 * s.showdowns) || (s.aggression !== null && s.aggression > 0.55 && s.counts[4] >= 10)) tag = '<span class="tag bad" title="Bets and raises a lot after the flop, or keeps losing showdowns after betting the river">bluffs</span>';
  else if (s.fold_to_bet !== null && s.fold_to_bet > 0.6 && facedBets >= 5) tag = '<span class="tag good" title="Folds to most bets after the flop">folds a lot</span>';
  else if (s.fold_to_bet !== null && s.fold_to_bet < 0.1 && facedBets >= 5) tag = '<span class="tag" title="Almost never folds to a bet after the flop">calls everything</span>';
  else if (s.vpip_pct > 0.6 && s.hands >= 10) tag = '<span class="tag" title="Plays most hands">loose</span>';
  const text = '<span class="hud" title="VPIP ' + pc(s.vpip_pct) + "%, PFR " + pc(s.pfr_pct) + "%, postflop aggression " + pc(s.aggression) + "%, fold to a bet " + pc(s.fold_to_bet) + "%, over " + s.hands + ' hands">' +
    pc(s.vpip_pct) + "/" + pc(s.pfr_pct) + " \u00b7 AGG " + pc(s.aggression) + " \u00b7 F2B " + pc(s.fold_to_bet) + " \u00b7 " + s.hands + "h</span>";
  return { text, tag };
}

function renderTrackTable() {
  const t = T();
  const h = t.hand;
  const seatsEl = $("#seats");
  const n = h ? h.players.length : t.setup.players.length;
  const hero = h ? h.hero : t.setup.hero;
  const button = h ? h.button : t.setup.button;
  const pos = seatPositions(n, hero);
  let html = "";
  for (let i = 0; i < n; i++) {
    const label = positionLabel((i - button + n) % n, n);
    const isHero = i === hero;
    if (!h) {
      const p = t.setup.players[i];
      const hud = hudParts(p.name);
      html += '<div class="seat setup' + (isHero ? " hero" : "") + '" style="left:' + pos[i].x + "%;top:" + pos[i].y + '%">' +
        '<div class="seat-head"><input class="name-in" data-tname="' + i + '" value="' + esc(p.name) + '" maxlength="24" aria-label="Name of seat ' + (i + 1) + '">' +
        '<span class="seat-pos">' + label + "</span>" +
        '<button class="dealer ' + (i === button ? "on" : "") + '" data-tdealer="' + i + '" title="Move the dealer button here">D</button></div>' +
        (n > 2 && !isHero ? '<button class="seat-x" data-tremove="' + i + '" title="Remove this player">&times;</button>' : "") +
        '<div class="stack-row"><span>Stack</span><input type="number" min="0" step="any" data-tstack="' + i + '" value="' + p.stack + '" aria-label="Stack of seat ' + (i + 1) + '"></div>' +
        '<div class="seat-foot">' + (isHero ? '<span class="chip-btn on">You</span>' : '<button class="chip-btn" data-thero="' + i + '">Sit here</button>') + hud.tag + "</div>" +
        '<div class="seat-hud">' + hud.text + "</div></div>";
      continue;
    }
    const p = h.players[i];
    const hud = hudParts(p.name);
    const win = h.phase === "done" && h.pay && h.pay[i] > 0;
    const cls = ["seat", isHero ? "hero" : "", p.folded ? "folded" : "", h.toAct === i ? "acting" : "", win ? "winner" : ""].join(" ");
    const cards = [0, 1].map((j) => cardButton(p.cards[j], 'data-pick="track:seat:' + i + ":" + j + '"')).join("");
    const sd = h.phase === "done" && t.showdown && t.showdown[i] ? '<span class="hud"><b>' + esc(t.showdown[i].hand) + "</b></span>" : "";
    const net = h.phase === "done" ? round2(h.pay[i] - p.total) : null;
    html += '<div class="' + cls + '" style="left:' + pos[i].x + "%;top:" + pos[i].y + '%">' +
      '<div class="seat-head"><span class="seat-name">' + esc(p.name) + '</span><span class="seat-pos">' + label + "</span>" + hud.tag + '<span class="grow"></span>' +
      (i === h.button ? '<span class="dealer on">D</span>' : "") + "</div>" +
      '<div class="seat-cards">' + cards + "</div>" +
      '<div class="seat-foot">' + (p.last ? '<span class="bubble ' + p.last.kind + '">' + esc(p.last.text) + "</span>" : "<span></span>") +
      '<span class="stack">' + num(p.stack) + (p.allin && h.phase !== "done" ? " all-in" : "") + "</span>" +
      (net !== null ? '<span class="net ' + (net > 0 ? "pos" : net < 0 ? "neg" : "") + '">' + signed(net) + "</span>" : "") + "</div>" +
      '<div class="seat-hud">' + (sd || hud.text) + "</div></div>";
  }
  seatsEl.innerHTML = html;
  $("#chips").innerHTML = h && h.phase === "betting" ? chipsHTML(h.players.map((p) => p.bet), pos, false) : "";
  $("#board").innerHTML = h
    ? h.board.map((c, i) => cardButton(c, 'data-pick="track:board:' + i + '"', false)).join("")
    : Array.from({ length: 5 }, () => cardHTML(null)).join("");
  let potText = "";
  if (h) {
    potText = "Pot " + num(potTotal(h));
    if (h.phase === "betting" && h.toAct !== null) {
      const L = legal(h);
      if (L.toCall > 0) potText += "  \u00b7  " + (h.toAct === h.hero ? "you call " : h.players[h.toAct].name + " calls ") + num(L.call);
    }
  } else if (t.setup.startPot > 0) potText = "Pot " + num(t.setup.startPot);
  $("#pot").textContent = potText;
  $("#table-hint").textContent = h
    ? "Click any card slot to set cards. Enter each action in the panel as it happens."
    : "Name the players and set their stacks, then start the hand. History is kept by name.";
  $("#add-seat").disabled = !!h || n >= 10;
  $("#remove-seat").disabled = !!h || n <= 2;
}

function adviceBox(h) {
  const t = T();
  const heroCards = h.players[h.hero].cards;
  if (!(heroCards[0] && heroCards[1])) return '<div class="note">Pick your two cards (click your card slots) to get the bot\'s advice.</div>';
  if (h.board.slice(0, BOARD_FOR_STREET[h.street]).some((c) => !c)) return '<div class="note">Finish the board cards to get advice.</div>';
  if (t.adviceLoading && !t.advice) return '<div class="note"><span class="spinner"></span> Working out what the bot would do\u2026</div>';
  const r = t.advice;
  if (!r) return "";
  if (r.error) return '<div class="error">' + esc(r.error) + "</div>";
  const adv = r.advice;
  const main = adv.pro || adv.cfr;
  if (!main) return "";
  const labels = adv.labels;
  const best = ["fold", "call", "raise"].reduce((x, y) => (main[y] > main[x] ? y : x));
  const rd = r.reads;
  const pc = (x) => Math.round(x * 100) + "%";
  let readNote = "No history on these opponents yet, so the bot plays its blueprint.";
  if (rd && rd.observed_actions > 0) {
    readNote = "From " + rd.observed_actions + " recorded postflop actions, the bot reads these opponents as folding to a bet " + pc(rd.fold_to_bet) + " of the time and betting or raising " + pc(rd.aggression) +
      " of the time after the flop (it treats " + pc(rd.neutral.fold_to_bet) + " and " + pc(rd.neutral.aggression) + " as normal) and adjusts its advice to that.";
  }
  return '<div class="verdict"><div class="src">Bot advice for you</div>' +
    '<div class="big"><span class="act-' + best + '">' + labels[best] + '</span> <span style="font-size:15px;color:var(--muted)">' + pct(main[best], 0) + " of the time</span></div>" +
    probRows(main, labels) +
    '<div class="note" style="margin-top:8px">Equity ' + pct(r.hero.equity) + " against " + r.spot.opponents + " opponent" + (r.spot.opponents === 1 ? "" : "s") +
    (r.hero.required_equity ? ", you need " + pct(r.hero.required_equity) + " to call" : "") + ". You hold " + esc(r.hero.hand) + ". " + readNote + "</div></div>";
}

function historyHTML() {
  const t = T();
  const hist = t.history;
  if (!hist) return '<h3>History</h3><div class="note">Loading\u2026</div>';
  let html = "<h3>Players (" + hist.total_hands + " recorded hand" + (hist.total_hands === 1 ? "" : "s") + ")</h3>";
  const names = Object.keys(hist.players).sort((a, b) => hist.players[b].hands - hist.players[a].hands);
  if (!names.length) {
    html += '<div class="note">Nothing recorded yet. Every hand you finish here is saved, and each player\'s tendencies build up under their name.</div>';
  } else {
    const pc = (x) => (x === null || x === undefined ? "\u2013" : Math.round(x * 100) + "%");
    html += '<table class="results hud-table"><tr><th>Player</th><th>Hands</th><th title="Voluntarily put money in preflop">VPIP</th><th title="Raised preflop">PFR</th><th title="Share of postflop actions that were bets or raises">AGG</th><th title="Folded to a bet after the flop">F2B</th><th title="Lost a showdown after betting the river">Bluffs</th><th>Net</th></tr>' +
      names.map((nm) => {
        const s = hist.players[nm];
        return "<tr><td>" + esc(nm) + "</td><td>" + s.hands + "</td><td>" + pc(s.vpip_pct) + "</td><td>" + pc(s.pfr_pct) + "</td><td>" + pc(s.aggression) + "</td><td>" + pc(s.fold_to_bet) +
          "</td><td>" + s.caught_bluffing + "</td><td><span class=\"" + (s.net >= 0 ? "pos" : "neg") + "\">" + signed(s.net) + "</span></td></tr>";
      }).join("") + "</table>";
  }
  if (hist.hands.length) {
    html += "<h3>Recent hands</h3><div class=\"log\">" + hist.hands.slice(0, 12).map((x) => {
      const heroName = x.hero !== null && x.hero !== undefined ? x.players[x.hero] : null;
      const net = heroName ? x.net[heroName] : null;
      return '<div class="row">#' + x.id + " \u00b7 " + (x.hero_cards ? esc(x.hero_cards) + " \u00b7 " : "") + (x.board ? esc(x.board) + " \u00b7 " : "") +
        "pot " + num(x.pot) + " \u00b7 " + esc(x.winners.join(", ")) + " won" + (net !== null && net !== undefined ? ' <span class="' + (net >= 0 ? "pos" : "neg") + '">(' + esc(heroName) + " " + signed(net) + ")</span>" : "") + "</div>";
    }).join("") + "</div>";
  }
  html += '<div class="note">Saved in ' + esc(hist.path) + ".</div>";
  if (hist.total_hands) {
    html += t.confirmClear
      ? '<div class="row-btns tight"><button class="ghost danger" data-t="clear-yes">Delete all history</button><button class="ghost" data-t="clear-no">Keep it</button></div>'
      : '<div class="row-btns tight"><button class="ghost" data-t="clear">Clear history</button></div>';
  }
  return html;
}

function trackPanel() {
  const t = T();
  const h = t.hand;
  let html = "<h2>Record a hand</h2>";
  if (!h) {
    const s = t.setup;
    html += '<p class="sub">Play out a real or practice hand step by step. You pick the cards and enter every action; the app keeps the pot and stacks, gives the bot\'s advice on your turns, and saves each hand so every player\'s tendencies build up over time.</p>' +
      '<div class="fields">' +
      '<label class="field">Small blind<input type="number" min="0" step="any" data-tset="sb" value="' + s.sb + '"></label>' +
      '<label class="field">Big blind<input type="number" min="0.01" step="any" data-tset="bb" value="' + s.bb + '"></label>' +
      '<label class="field">Starting pot<input type="number" min="0" step="any" data-tset="startPot" value="' + s.startPot + '" title="Antes or dead money already in the pot"></label></div>' +
      '<div class="row-btns"><button class="primary" data-t="start">Start hand</button></div>' +
      '<div class="note">The bot was trained on fixed-limit play (bets of one big blind before the turn, two after), so its advice is exact for those sizes and a guide for others.</div>';
    if (t.error) html += '<div class="error">' + esc(t.error) + "</div>";
    return html + historyHTML();
  }
  const street = STREET_TITLES[h.street];
  html += '<div class="spot-line"><div><b>' + street + "</b> \u00b7 pot <b>" + num(potTotal(h)) + "</b>" + (h.startPot ? " (" + num(h.startPot) + " starting pot)" : "") +
    " \u00b7 biggest bet <b>" + num(h.currentBet) + "</b></div>" +
    "<div>Blinds " + num(h.sb) + "/" + num(h.bb) + " \u00b7 your stack <b>" + num(h.players[h.hero].stack) + "</b> \u00b7 you have <b>" + num(h.players[h.hero].bet) + "</b> in this street</div></div>";
  if (h.phase === "betting") {
    const p = h.players[h.toAct];
    const L = legal(h);
    const you = h.toAct === h.hero;
    const suggest = t.raiseTo === "" ? L.suggestTo : t.raiseTo;
    html += '<div class="decision"><b>' + (you ? "Your turn" : esc(p.name) + " to act") + "</b>" +
      '<div class="bet-facts"><span>Bet <b>' + num(p.bet) + "</b></span><span>To call <b>" + num(L.toCall) + "</b></span><span>Stack <b>" + num(p.stack) + "</b></span></div>" +
      '<div class="acts">' + (L.toCall > 0 ? '<button class="btn-fold" data-tact="fold">Fold</button>' : "") +
      '<button class="btn-call" data-tact="call">' + (L.toCall > 0 ? "Call " + num(L.call) + (L.call < L.toCall ? " all-in" : "") : "Check") + "</button>" +
      (L.canRaise ? '<button class="btn-raise" data-tact="raise">' + (L.isBet ? "Bet " : "Raise to ") + num(Math.min(L.maxTo, Math.max(+suggest || 0, 0))) + "</button>" : "") + "</div>";
    if (L.canRaise) {
      const potAfterCall = potTotal(h) + L.toCall;
      const half = Math.min(L.maxTo, Math.max(L.minTo, round2(h.currentBet + potAfterCall / 2)));
      const full = Math.min(L.maxTo, Math.max(L.minTo, round2(h.currentBet + potAfterCall)));
      html += '<div class="raise-row"><label>' + (L.isBet ? "Bet" : "Raise to") + ' <input type="number" min="' + L.minTo + '" max="' + L.maxTo + '" step="any" data-traise value="' + suggest + '"></label>' +
        '<button class="ghost" data-tsize="' + L.minTo + '">Min</button><button class="ghost" data-tsize="' + half + '">\u00bd pot</button>' +
        '<button class="ghost" data-tsize="' + full + '">Pot</button><button class="ghost" data-tsize="' + L.maxTo + '">All-in</button></div>';
    }
    if (you) html += adviceBox(h);
    html += "</div>";
  } else if (h.phase === "deal") {
    const next = STREET_TITLES[h.street + 1];
    const need = BOARD_FOR_STREET[h.street + 1];
    const missing = h.board.slice(0, need).some((c) => !c);
    html += '<div class="decision"><b>Betting on the ' + street.toLowerCase() + " is done.</b>" +
      '<div class="note">' + (missing ? "Click the board to pick the " + next.toLowerCase() + (need === 3 ? " (three cards)" : " card") + ", then continue." : "The " + next.toLowerCase() + " is set.") + "</div>" +
      '<div class="row-btns"><button class="primary" data-t="street" ' + (missing ? "disabled" : "") + ">Continue to the " + next.toLowerCase() + "</button></div></div>";
  } else if (h.phase === "showdown") {
    const live = liveSeats(h);
    html += '<div class="decision"><b>Showdown</b><div class="note">Enter the cards each player showed and let the app find the winner, or tick who won.</div>' +
      '<div class="row-btns"><button class="primary" data-t="winner">Find the winner</button></div>' +
      '<div class="pick-list">' + live.map((i) => '<label class="check"><input type="checkbox" data-tpick="' + i + '" ' + (t.picked.includes(i) ? "checked" : "") + "> " + esc(h.players[i].name) + "</label>").join("") + "</div>" +
      '<div class="row-btns tight"><button class="ghost" data-t="award">Award the pot to the ticked players</button></div></div>';
  } else if (h.phase === "done") {
    const lines = h.players.map((p, i) => ({ p, i, net: round2(h.pay[i] - p.total) })).filter((x) => h.pay[x.i] > 0);
    html += '<div class="decision"><b>Hand over.</b> ' + lines.map((x) => (x.i === h.hero ? "You win " : esc(x.p.name) + " wins ") + num(h.pay[x.i])).join(", ") + "." +
      '<div class="note">' + (t.saved ? "Saved to history (" + t.saved + " hands recorded). " : "Saving\u2026 ") + "Stacks carry over and the button moves on.</div>" +
      '<div class="row-btns"><button class="primary" data-t="next">Next hand</button><button class="ghost" data-t="setup">Change players</button></div></div>';
  }
  if (t.error) html += '<div class="error">' + esc(t.error) + "</div>";
  if (h.phase !== "done") {
    html += '<div class="row-btns tight"><button class="ghost" data-t="undo" ' + (t.undo.length ? "" : "disabled") + ">Undo</button>" +
      '<button class="ghost" data-t="abandon" title="Throw this hand away without saving it">Abandon hand</button></div>';
  }
  if (h.actions.length) {
    html += '<h3>This hand</h3><div class="log hand-log">' + h.actions.map((a) => {
      const you = a.seat === h.hero;
      const who = you ? "You" : h.players[a.seat].name;
      const verb = (w) => (you ? w : w + "s");
      const what = a.action === "raise" ? verb("raise") + " to " + num(a.to) : a.action === "bet" ? verb("bet") + " " + num(a.to) : a.action === "call" ? verb("call") + " " + num(a.amount) : verb(a.action);
      return '<div class="row">' + STREET_TITLES[a.street] + " \u00b7 " + esc(who) + " " + what + "</div>";
    }).join("") + "</div>";
  }
  return html + historyHTML();
}

function renderTrack() {
  renderTrackTable();
  $("#panel").innerHTML = trackPanel();
  const log = $("#panel .hand-log");
  if (log && T().hand) log.scrollTop = log.scrollHeight;
  setTimeout(maybeAdvise, 0);
}

/* ---------- events ---------- */

document.addEventListener("click", (ev) => {
  if (state.mode !== "track") return;
  const el = ev.target.closest("button");
  if (!el) return;
  const t = T();
  const d = el.dataset;
  if (d.t === "start") return startHand();
  if (d.t === "street") return startStreet();
  if (d.t === "undo") return undo();
  if (d.t === "abandon") { t.hand = null; t.undo = []; t.error = null; return render(); }
  if (d.t === "winner") return findWinner();
  if (d.t === "award") return awardPicked();
  if (d.t === "next") return nextHand();
  if (d.t === "setup") {
    t.setup.players = t.hand.players.map((p) => ({ name: p.name, stack: p.stack }));
    t.setup.button = (t.hand.button + 1) % t.hand.players.length;
    t.hand = null;
    return render();
  }
  if (d.t === "clear") { t.confirmClear = true; return render(); }
  if (d.t === "clear-no") { t.confirmClear = false; return render(); }
  if (d.t === "clear-yes") {
    t.confirmClear = false;
    return api("/api/tracker", undefined, "DELETE").then((r) => { t.history = r; render(); }).catch((e) => { t.error = e.message; render(); });
  }
  if (d.tact) return act(d.tact);
  if (d.tsize !== undefined) { t.raiseTo = +d.tsize; return render(); }
  if (d.tdealer !== undefined) { t.setup.button = +d.tdealer; return render(); }
  if (d.thero !== undefined) { t.setup.hero = +d.thero; return render(); }
  if (d.tremove !== undefined) {
    const i = +d.tremove;
    const s = t.setup;
    if (s.players.length <= 2 || i === s.hero) return;
    s.players.splice(i, 1);
    if (s.hero > i) s.hero -= 1;
    if (s.button > i) s.button -= 1;
    s.button = Math.min(s.button, s.players.length - 1);
    return render();
  }
});

document.addEventListener("input", (ev) => {
  if (state.mode !== "track") return;
  const el = ev.target;
  const d = el.dataset;
  const t = T();
  if (d.tname !== undefined) t.setup.players[+d.tname].name = el.value;
  else if (d.tstack !== undefined) t.setup.players[+d.tstack].stack = el.value === "" ? 0 : +el.value;
  else if (d.tset !== undefined) {
    t.setup[d.tset] = el.value === "" ? 0 : +el.value;
    if (d.tset === "startPot") $("#pot").textContent = t.setup.startPot > 0 ? "Pot " + num(t.setup.startPot) : "";
  } else if (d.traise !== undefined) {
    t.raiseTo = el.value === "" ? "" : +el.value;
    const btn = document.querySelector('[data-tact="raise"]');
    if (btn && t.hand) btn.textContent = (legal(t.hand).isBet ? "Bet " : "Raise to ") + num(+el.value || 0);
  }
});

document.addEventListener("change", (ev) => {
  if (state.mode !== "track") return;
  const el = ev.target;
  const d = el.dataset;
  const t = T();
  if (d.tpick !== undefined) {
    const i = +d.tpick;
    t.picked = el.checked ? [...new Set([...t.picked, i])] : t.picked.filter((x) => x !== i);
  } else if (d.tname !== undefined) render();
});

function trackAddSeat() {
  const s = T().setup;
  if (T().hand || s.players.length >= 10) return;
  let k = s.players.length + 1;
  const names = new Set(s.players.map((p) => p.name));
  while (names.has("Player " + k)) k += 1;
  s.players.push({ name: "Player " + k, stack: s.players[s.hero] ? s.players[s.hero].stack || 100 : 100 });
  render();
}

function trackRemoveSeat() {
  const s = T().setup;
  if (T().hand || s.players.length <= 2) return;
  const i = s.players.length - 1 === s.hero ? s.players.length - 2 : s.players.length - 1;
  s.players.splice(i, 1);
  if (s.hero > i) s.hero -= 1;
  s.button = Math.min(s.button, s.players.length - 1);
  render();
}
